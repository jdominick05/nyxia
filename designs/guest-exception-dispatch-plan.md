# Guest Exception Dispatch Plan - Documented Windows x64 VEH / Unhandled-Exception Filter Bridge (issue #164)

## 1. Context and privacy-safe observed gap

M8P Phase 0 (issue #158, PR #163, merged before this slice) diagnosed the
post-`ID3D12DescriptorHeap::GetCPUDescriptorHandleForHeapStart` guest
`BREAKPOINT` and, separately, recorded a documented Win32 x64
exception-dispatch gap observed during earlier guest startup:

- The guest called `SetUnhandledExceptionFilter` with a nonzero guest handler.
  Nyxia's HLE stored that value in `KernelContext::unhandled_exception_filter`
  and returned the previous stored value, but no production path ever invoked
  the stored handler. The HLE trace line for that call is emitted only when the
  HLE trace gate is enabled.
- Guest `AddVectoredExceptionHandler` registrations are stored in a
  process-global HLE table, but guest VEH handlers are dispatched only from
  Nyxia's synthetic `RaiseException` path. No guest VEH registrations were
  observed (`AddVectoredExceptionHandler` count 0), and the real guest
  `BREAKPOINT` did not reach any guest VEH handler.
- The real guest `BREAKPOINT` reached only the host diagnostic VEH in
  `boot_cli.rs` (which always returns `EXCEPTION_CONTINUE_SEARCH`), then guest
  frame-based SEH (no guest handler caught it), then the host process's
  top-level unhandled filter/default handling. Process exit code matched the
  breakpoint code, with zero host/external VEH faults and zero guest
  `ACCESS_VIOLATION` faults.

This is a documented Win32 contract gap, not a proven explanation for the
residual post-handle breakpoint. Phase 0 showed the guest held the exact
returned CPU handle in `RAX`, the backing was unchanged, no host API call
occurred after handle retrieval, and the breakpoint was the first guest
breakpoint. This slice is therefore separate and **must not claim to clear or
advance issue #158's boundary**. It also **does not touch issue #166** (the
separate deferred hardening issue) or any descriptor-handle/validation
behavior.

The plan and any committed tests/addendum contain no raw addresses, observed
module names or RVAs, raw log excerpts, machine paths, session IDs, title or
archive names, or pinned test counts.

## 2. Scope, clean-room wall, and explicit deferrals

### 2.1 In scope (minimal documented contract)

1. Lock-free, allocation-free, panic-free guest VEH registration/removal and
   dispatch storage, with documented `First` ordering and snapshot semantics.
2. A shared exception-dispatch helper that validates/copies documented
   `EXCEPTION_POINTERS`/`EXCEPTION_RECORD`/`CONTEXT` fields without unsafe
   dereferences and maps documented exception dispositions.
3. Host Windows x64 VEH bridge shim that delivers real OS exceptions whose
   thread context `Rip` is inside a registered guest module span to the stored
   guest VEH handlers in documented order, passing the OS-provided
   `EXCEPTION_POINTERS*` through unchanged.
4. Host Windows x64 top-level unhandled-exception filter shim registered with
   `SetUnhandledExceptionFilter` at the documented post-SEH interception point,
   dispatching to the active guest context's stored filter, chaining the saved
   previous host filter for host/non-guest faults, and restoring the previous
   host filter on teardown.
5. A host TLS entry/restore guard that safely switches the faulting thread
   between guest and host `gs:[0x58]` TLS pointers when entering/leaving the
   host shims and around guest handler calls.
6. Synthetic and isolated Windows x64 tests only; cross-platform builds remain
   green with Windows x64 gating and no-op host registration elsewhere.
7. Wiring the Windows x64 host shims into the app boot-probe scopes alongside
   `DiagnosticVehGuard` so diagnostic telemetry remains first and its existing
   caps/summary schema are preserved.
8. Synthetic `RaiseException` path reusing the shared dispatch helper without
   heap allocation or registry locking, with its documented context limitation
   made explicit.

### 2.2 Out of scope / stop boundaries

- No title data, disassembly, code-byte inspection, private runtime sources,
  emulator code, undocumented console layouts, driver-specific descriptor
  bytes, handle bit patterns, or title-specific behavior.
- No changes to `nyxia-d3d12`, descriptor-heap/CPU-handle logic, or issue #158
  boundary claims; no changes to issue #166 hardening.
- No new dependencies, no Gantry modifications, no `nyxia-os` public trait
  changes, no cheat/private-runtime provenance.
- No emulation of termination, error dialogs, WER, or debugger behavior inside
  HLE; documented dispositions are returned to the OS and the OS performs its
  documented continuation/termination behavior.
- No undocumented mutation of guest `CONTEXT`, no code-byte reads, no
  disassembly, and no reading guest stack/registers beyond documented fields of
  OS-provided structures.

### 2.3 Explicit deferrals (owner decisions, not silent omissions)

- **`AddVectoredContinueHandler` / `RemoveVectoredContinueHandler`:** these
  exports do not exist today and are not added in this slice. Adding them
  requires a separate documented post-SEH vectored-continue interception point
  (Windows calls vectored continue handlers after frame-based handlers return
  continue-search) and an owner scope decision. No export is silently added or
  claimed.
- **Real fail-fast / WER (`RaiseFailFastException`):** remains the existing
  offline/test-safe no-op with its gated trace; fail-fast exceptions bypass all
  handlers per public documentation and are not bridged here.
- **`DebugBreak`:** remains the existing HLE thunk; real guest breakpoint
  instructions (for example a trap executed by guest code) are what this slice
  bridges.
- **Guest direct `UnhandledExceptionFilter` HLE export:** remains the existing
  offline-safe stub; the host top-level shim does not call the guest HLE stub.
- **Synthetic `RaiseException` real-context/SEH/UEF parity:** see Section 5.5
  and owner decision D2 in Section 6.3. The synthetic path does not create a resumable context
  and explicitly documents its limitation instead of guessing.

## 3. Clean-room sources and public contract anchors

### 3.1 Public Microsoft documentation and Windows SDK headers

Only public Microsoft documentation/public headers and public MIT Gantry crates
at the workspace pin are used, plus this repository:

- `EXCEPTION_POINTERS` (`winnt.h`): pointer to `EXCEPTION_RECORD` plus pointer to
  `CONTEXT`.
- `EXCEPTION_RECORD` / `EXCEPTION_RECORD64` (`winnt.h`): `ExceptionCode`,
  `ExceptionFlags`, `ExceptionRecord`, `ExceptionAddress`, `NumberParameters`,
  `ExceptionInformation[EXCEPTION_MAXIMUM_PARAMETERS]`; documented
  `EXCEPTION_NONCONTINUABLE` and software-origin flags; access-violation read/
  write/execute and fault-address parameters; `NumberParameters` bounds.
- `CONTEXT` x64 (`winnt.h`): public register layout including `ContextFlags`,
  `Rax` through `R15`, `Rip`, `Rsp`, and vector/debug fields; only `Rip` is
  read by the HLE bridge (via a documented prefix with compile-time offset
  assertions), and handlers receive the original mutable `CONTEXT*` pointer.
- `AddVectoredExceptionHandler`: `First` nonzero registers as first called
  (until a subsequent first handler is registered), zero registers as last;
  returns a non-NULL handle on success, NULL on failure. `RemoveVectoredExceptionHandler`:
  nonzero on success, zero on failure.
- `Vectored Exception Handling` overview: vectored handlers are called in the
  order added, after debugger first-chance notification (no debugger attached
  here), before stack unwinding/frame-based exception handling.
- `PVECTORED_EXCEPTION_HANDLER`: `LONG (PEXCEPTION_POINTERS)`; return
  `EXCEPTION_CONTINUE_EXECUTION` to return control to the exception point, or
  `EXCEPTION_CONTINUE_SEARCH` to continue handler search. Public remarks warn
  handlers should not acquire synchronization objects or allocate memory;
  Microsoft's `Using a Vectored Exception Handler` sample documents modifying
  `Context->Rip` and returning `EXCEPTION_CONTINUE_EXECUTION`.
- `SetUnhandledExceptionFilter`: supersedes the top-level exception filter for
  all current/future threads; returns the previous filter (NULL if none). The
  filter takes `LPEXCEPTION_POINTERS`, runs in the faulting thread context, and
  returns:
  - `EXCEPTION_CONTINUE_SEARCH` (0): proceed with normal `UnhandledExceptionFilter`
    execution (error mode flags/default reporting);
  - `EXCEPTION_EXECUTE_HANDLER` (1): return from `UnhandledExceptionFilter` and
    execute the associated handler, usually process termination;
  - `EXCEPTION_CONTINUE_EXECUTION` (-1): return from `UnhandledExceptionFilter`
    and continue execution from the exception point; the filter is explicitly
    allowed to modify continuation state via `LPEXCEPTION_POINTERS`.
- `UnhandledExceptionFilter`: receives `EXCEPTION_POINTERS`; is the last-chance
  top-level filter path; public docs describe default reporting/termination
  and the same disposition values.
- `AddVectoredContinueHandler` / `RemoveVectoredContinueHandler`: documented
  existence and `First` ordering (deferred in this slice).
- `RaiseException`: continuable/noncontinuable flags, argument count limited to
  `EXCEPTION_MAXIMUM_PARAMETERS`, arguments ignored when pointer is NULL;
  `RaiseFailFastException` bypasses all handlers; `DebugBreak` is distinct.
- `Exception Dispatching` / `Frame-based Exception Handling` / Microsoft
  public x64 exception-handling documentation: frame-based `.pdata`
  `RUNTIME_FUNCTION` tables registered with the OS (`RtlAddFunctionTable` in
  `seh.rs`) are searched after vectored exception handlers and before the
  top-level unhandled filter/default handling; `ExceptionContinueExecution` vs
  `ExceptionContinueSearch` dispositions; `RtlUnwindEx` landing pads.
- Public Microsoft-hosted archived Windows exceptional-handling discussion on
  dispatch ordering (VEH before frame-based filters, top-level filter after
  frame-based filters fail, vectored continue handlers after frame handlers) is
  used only as corroboration of the public docs above, not as a source of code
  or undocumented layout.

### 3.2 Nyxia repository anchors verified (read-only Planner)

- `designs/m8p-residual-breakpoint-plan.md`: Phase 0 gap context, Branch B
  exception-dispatch allowance, and Section 11 privacy-safe addendum (including
  nonzero stored `SetUnhandledExceptionFilter`, zero guest VEH registrations,
  real breakpoint not dispatched, zero host/external VEH faults and zero guest
  `ACCESS_VIOLATION`, and rule not to claim #158 clearance).
- `crates/nyxia-hle/src/win32_extra.rs`: `VEH_HANDLERS` as
  `LazyLock<Mutex<Vec<...>>>`, `NEXT_VEH_HANDLE`; `win64_add_vectored_exception_handler`,
  `win64_remove_vectored_exception_handler`; `win64_raise_exception` builds a
  stack `ExceptionRecord` with `exception_address = 0` and
  `context_record = null`, clones handlers under a mutex, allocates a `Vec`,
  and breaks on dispositions `-1` or `1`; `win64_raise_fail_fast_exception`;
  export registration in `register_win32_extra_exports` (m6j group).
- `crates/nyxia-hle/src/kernel.rs`: `KernelContext` field
  `unhandled_exception_filter: AtomicUsize` and constructor initialization;
  `win64_set_unhandled_exception_filter` swap + gated trace;
  `win64_unhandled_exception_filter` stub returning
  `EXCEPTION_EXECUTE_HANDLER`; `ACTIVE_KERNEL` thread-local stack,
  `KernelContext::enter/current`, `WorkerContextGuard`, `create_thread` and
  `run_guest_entry`; `active_ctx()` helper and export registration.
- `crates/nyxia-hle/src/seh.rs`: `OnceLock<Mutex<...>>` span registry,
  `RtlAddFunctionTable`/`RtlDeleteFunctionTable` Windows x64 registration,
  `lookup_module_base_for_pc` (currently takes the mutex).
- `crates/nyxia-hle/src/tls_bridge.rs`: `GuestTlsExecScope`, inline TEB swap
  frame layout, `nyxia_guest_to_host_bridge` `.seh_proc` with unwind handler,
  `nyxia_bridge_seh_handler`, trampoline wrapping.
- `crates/nyxia-hle/src/tls.rs`: `read_gs_tls_pointer`/`write_gs_tls_pointer`
  Win64 TEB `gs:[0x58]` access, `GuestStaticTlsGuard`, swap-frame setup with
  `host_tls_ptr`/`guest_tls_ptr`/`in_guest`, placeholder frame behavior.
- `crates/nyxia-hle/src/modules.rs`: `wrap_host_thunks` on base exports and
  `register_export`; `crates/nyxia-hle/src/exports.rs` export resolution.
- `crates/nyxia-hle/src/trace.rs`: `HleTraceCategory::Exception`,
  `HLE_EXCEPTION_TRACE_LIMIT`, `should_trace_capped`, `record_hle_call`,
  `clear_hle_trace`; ring capacity and per-category caps.
- `crates/nyxia-app/src/boot_cli.rs`: `veh` module (`Win64Context` offset
  assertions, `diagnostic_veh_handler`, `DiagnosticVehGuard::install/drop`,
  host fault log/guest fault/guest breakpoint counters and caps,
  `snapshot_fault_counts`, `SetThreadStackGuarantee` reservation, install sites
  in Init and Entry stages); `boot_summary.rs` diagnostic schema/footer.
- Existing tests: `crates/nyxia-hle/tests/win32_tail_tests.rs` export list and
  synthetic `RaiseException` VEH argument test; `sync_diag_tests.rs` exception
  trace cap tests; `live_boot_tests.rs` synthetic `PeBuilder`, `.pdata`/SEH
  unwind and TLS bridge tests; `pe_and_kernel_tests.rs` `SetUnhandledExceptionFilter`/
  `UnhandledExceptionFilter` assertions; app boot/VEH unit tests.

## 4. Documented dispatch order and contract mapping

```
real OS exception in guest code
  -> debugger first-chance (none in runtime)
  -> host VEH list (head first):
       1. app DiagnosticVehGuard (Registered First; logs/counts only;
          always EXCEPTION_CONTINUE_SEARCH; existing caps unchanged)
       2. HLE host guest-dispatch shim (registered tail; gated on guest RIP;
          snapshots guest VEH handlers, calls them in documented order,
          returns CONTINUE_EXECUTION only when a handler returns -1,
          otherwise CONTINUE_SEARCH)
  -> guest frame-based SEH through OS `.pdata` tables registered by seh.rs
  -> OS vectored continue handlers (guest VEH continue export deferred; no HLE
     dispatch at this stage)
  -> OS top-level unhandled filter: HLE host filter shim:
       - for guest RIP and an active guest-configured top-level filter:
         invoke stored guest filter with the same real EXCEPTION_POINTERS*,
         map its documented disposition back to the OS;
       - for host/non-guest or no guest filter: chain saved previous host
         filter (or return CONTINUE_SEARCH when none);
       - never called from the VEH shim.
  -> OS default handling (if no disposition resumed/handled)
```

Key decisions:

- **One host VEH shim for guest VEH dispatch.** The guest VEH table is HLE
  state, not an OS VEH list; the host shim is the single OS callback registered
  around guest execution. It does not invoke the unhandled-exception filter.
- **Separate post-SEH host unhandled-filter shim.** `SetUnhandledExceptionFilter`
  is a process-wide OS replacement; the shim forwards guest faults after guest
  frame SEH has had its documented chance. Calling the guest filter from the
  VEH shim would preempt guest frame SEH and contradict the documented order.
- **Host `SetUnhandledExceptionFilter` shim, not a stable-Rust `__try` entry
  wrapper.** Stable Rust has no `__try`; an entry-thread wrapper would miss
  guest-created/worker threads, whereas the OS top-level filter runs in the
  context of whichever thread faults. Previous host filter is saved, chained
  for non-guest faults, and restored on guard teardown.
- **`CONTINUE_EXECUTION` for real OS exceptions is pass-through, not HLE
  emulation.** The OS supplies valid `EXCEPTION_POINTERS` with real
  `CONTEXT`; guest handlers/filters receive that pointer and may use the
  documented mutable context/information exactly as on Windows. When a handler
  returns `EXCEPTION_CONTINUE_EXECUTION`, the shim returns the same disposition
  to the OS; the OS performs documented context restoration/resumption. HLE
  never copies, synthesizes, or rewrites the real `CONTEXT`.
- **No dispatch from synthetic `RaiseException` to SEH/UEF.** Synthetic
  `RaiseException` has no OS exception dispatch frames; it only invokes the
  guest VEH chain (existing HLE behavior) and cannot resume/restore a real
  context. Its limitation is documented rather than faked.

## 5. Concrete implementation design

### 5.1 Documented x64 ABI types and constants

Add a cohesive module `crates/nyxia-hle/src/exception_dispatch.rs` (re-exported
thinly from `lib.rs`) containing:

- `EXCEPTION_CONTINUE_SEARCH` (0), `EXCEPTION_CONTINUE_EXECUTION` (-1),
  `EXCEPTION_EXECUTE_HANDLER` (1), `EXCEPTION_MAXIMUM_PARAMETERS` (15),
  `EXCEPTION_NONCONTINUABLE`, `EXCEPTION_BREAKPOINT`,
  `EXCEPTION_STACK_OVERFLOW`, `EXCEPTION_ACCESS_VIOLATION`, and other public
  code constants as needed for validation/tests (symbolic names, public docs).
- `#[repr(C)] ExceptionRecord`, `ExceptionPointers`, and a documented
  `CONTEXT`-prefix view for `Rip` with compile-time `offset_of!`/size assertions
  against the public Win64 layout (`ExceptionRecord` fields through
  `ExceptionInformation`, `ExceptionPointers` two pointers, `CONTEXT.Rip`
  offset). Existing private duplicates in `win32_extra.rs` and layout copies in
  `boot_cli.rs` can reference/reuse the shared documented layout; app
  diagnostic behavior must not change.
- Disposition mapping helpers and documented constants only; no undocumented
  fields are read or written.

### 5.2 Lock-free guest VEH registry (all platforms, no allocation on dispatch)

Replace `LazyLock<Mutex<Vec<(usize, usize)>>>` with fixed-capacity atomic slots
(`MAX_VEH_HANDLERS`, a small fixed constant with headroom, sized independently
of guest input; full table returns NULL from registration like a documented
`AddVectoredExceptionHandler` failure):

- Each slot has per-slot seqlock `seq: AtomicU32`, `handle: AtomicUsize`,
  `handler: AtomicUsize`, `order: AtomicU64`, `first: AtomicBool`,
  `active: AtomicBool`.
- Registration/removal serialization uses a writer `Mutex` (never acquired by
  the dispatch path). Registration validates nonzero handler, allocates a
  unique nonzero handle from an atomic counter (skipping zero on wrap),
  assigns a monotonic order, publishes handler/order/first and active under the
  seqlock even/odd protocol. Removal finds the matching active handle, clears
  under the seqlock, and returns nonzero on success (zero for null/unknown).
- Dispatch snapshots active entries into a fixed stack array with bounded
  per-slot seqlock retries; any unstable/torn slot is skipped fail-safe (never
  a partial/zero handler call). Ordering matches public docs and existing
  behavior: all `First != 0` entries run before all `First == 0` entries; within
  `First` entries newest registration first; within `First == 0` entries oldest
  registration first (equivalent to existing head-insert/front vs append/tail).
- Snapshot semantics: a dispatch uses the table as observed at snapshot time;
  concurrent registration may or may not appear in the current dispatch;
  concurrent removal after snapshot may allow one in-flight call, and after
  `RemoveVectoredExceptionHandler` returns no new dispatch includes it. No lock
  is held across guest handler calls.
- On non-Windows, registration/removal and synthetic dispatch still compile and
  retain neutral behavior; no OS VEH API is called.

### 5.3 Lock-free guest module span lookup for the exception path

`seh.rs` currently stores live spans in `OnceLock<Mutex<...>>`, and
`lookup_module_base_for_pc` takes that mutex. Calling it from a fault path can
lock and deadlock if the fault occurs while that lock is held. Add a fixed
atomic span snapshot table in `seh.rs`:

- Writers already hold the existing span mutex on register/drop; update
  seqlock-protected atomic slots (`seq`, `id`, `base`, `image_size`, `active`)
  for every insert/remove and rebuild/clear overflow conservatively when the
  table is at capacity or spans drop. Fixed capacity sized for realistic module
  counts; overflow never corrupts memory.
- Add a crate-internal lock-free, allocation-free, panic-free lookup used by the
  exception shims (`lookup_module_base_for_pc_for_exception`): returns `Some(base)`
  only for a coherent entry covering `pc`; returns `None` on not found, unstable
  retry exhaustion, zero/invalid `pc`, or overflow fail-closed. Never takes a
  mutex.
- Preserve existing public `lookup_module_base_for_pc` semantics: try the
  lock-free table first; if unavailable/overflowed/not found, fall back to the
  existing locked registry so existing diagnostics and tests are unchanged.
- No span data is dereferenced for gating (only numeric base/size comparisons
  with checked arithmetic).

### 5.4 Host TLS entry/restore guard

Add a crate-internal Windows x64 guard (for example `HostTlsEntryGuard` in
`tls_bridge.rs`, with `tls.rs` exposing an internal `read_gs_tls_pointer`
wrapper) used at the very top of both host OS shims and around guest callback
calls:

- Before touching any Rust thread-local state, `KernelContext::current`, or HLE
  API, read the current thread's `ThreadTlsSwapFrame` through the existing
  inline TEB slot (independent of `gs:[0x58]`) and save the exact current
  `gs:[0x58]` pointer via the existing documented TEB pointer access.
- If a swap frame exists and the saved pointer differs from
  `frame.host_tls_ptr`, save `frame.in_guest`, set `frame.in_guest = 0`, write
  `frame.host_tls_ptr` to `gs:[0x58]`, and record `swapped = true`. On a normal
  host thread with no swap frame, host TLS is already active (the app runtime
  installs a swap frame for guest threads through `GuestStaticTlsGuard` when
  the Slot-0 bridge is available); a no-frame host shim only performs
  fail-safe checks that do not access Rust thread-local state. If the Windows
  x64 Slot-0 bridge is unavailable and a non-bridge guest TLS mode could be
  active, the host shims fail closed before Rust TLS-dependent dispatch
  (`EXCEPTION_CONTINUE_SEARCH` / previous-filter/default chain) rather than
  risk running host Rust code with guest `gs:[0x58]`; this matches the
  runtime's existing Slot-0 dependency and is documented as an owner decision
  (D8) rather than introducing a second TLS architecture here.
- Drop/exit restores the exact saved `gs:[0x58]` pointer and previous
  `in_guest` value when swapped. All return paths of the shims restore before
  returning to the OS. No panic, allocation, locking, or formatting.
- Around each guest VEH handler/filter call, use the existing
  `GuestTlsExecScope::enter()` while host TLS is active (so `in_guest` is 0 and
  the scope sets guest TLS/`in_guest = 1` for the handler and restores host TLS
  on return). This matches the existing synthetic path and bridge trampoline
  behavior: guest handlers can execute guest code/call HLE thunks with guest
  TLS, while host HLE code always runs with host TLS.
- Explicitly document the unwind boundary: normal handler/filter returns and
  reentrant fault searches are covered; if a guest handler causes an OS
  exception that unwinds across host shim frames without returning, Phase 1
  relies on fail-safe reentrancy/OS behavior and records this as a later phase
  decision (owner decision D6), not an undocumented TLS/context guarantee.

### 5.5 Shared dispatch helper and disposition mapping

Provide internal helpers used by both the synthetic HLE path and the Windows x64
OS shims, plus public guard/constants/types for app/tests:

1. **Validation and context handling**
   - OS shims receive an OS-provided `EXCEPTION_POINTERS*`: validate
     `exception_info`, `ExceptionRecord`, and `ContextRecord` are non-null before
     reading documented fields. Read `ExceptionCode`, `ExceptionFlags`,
     `NumberParameters` clamped to `EXCEPTION_MAXIMUM_PARAMETERS`, and `Rip`
     from the documented `CONTEXT` prefix; never dereference any guest-supplied
     pointer from the record/context.
   - Gate on `lookup_module_base_for_pc_for_exception(rip)` for OS shims. Host
     or unknown RIP never dispatches guest handlers/filters.
   - Real OS events/codes delivered for guest RIP: every Windows user-mode
     exception whose `ContextRecord.Rip` lies in a registered guest module span,
     including hardware/CPU exceptions such as `EXCEPTION_BREAKPOINT`,
     `EXCEPTION_ACCESS_VIOLATION`, `EXCEPTION_ILLEGAL_INSTRUCTION`,
     `EXCEPTION_INT_DIVIDE_BY_ZERO`, `EXCEPTION_PRIV_INSTRUCTION`,
     `EXCEPTION_SINGLE_STEP`, and custom software/OS exception codes, except
     `EXCEPTION_STACK_OVERFLOW` (skipped fail-safe below); debugger-only events
     are not delivered because no debugger is attached. The synthetic HLE
     `RaiseException` path delivers only the API-supplied `ExceptionCode`/flags
     to the guest VEH chain (no OS SEH/UEF dispatch; see Section 6.3/D2).
   - Skip guest dispatch fail-safe for `EXCEPTION_STACK_OVERFLOW` (avoid
     secondary stack fault below the diagnostic stack guarantee; return
     `EXCEPTION_CONTINUE_SEARCH` / default chaining) and for null/invalid
     pointers.
   - Pass the original OS `EXCEPTION_POINTERS*` directly to guest handlers and
     filters without copying or modifying the record/context. Context edits by
     guest handlers/filters (documented mutable `CONTEXT`) are seen by the OS
     when the shim returns `EXCEPTION_CONTINUE_EXECUTION`.
   - Synthetic `RaiseException` builds an `EXCEPTION_RECORD` and
     `EXCEPTION_POINTERS` on the stack from the API arguments:
     `ExceptionCode = dwExceptionCode`, `ExceptionFlags = dwExceptionFlags`,
     `ExceptionRecord = null`, `ExceptionAddress = 0`,
     `NumberParameters` bounded to `EXCEPTION_MAXIMUM_PARAMETERS`, and copies
     arguments only when `lpArguments` is non-null and passes a readability
     check via public `VirtualQuery` (or equivalent bounded validation).
     `ContextRecord = null`; this limitation is explicit and tested (Section
     10.1 item 3).

2. **Reentrancy/fault guard**
   - Per-thread const-initialized `Cell<u32>` accessed only with `try_with`
     after host TLS is active; no allocation, no lock, no unwrap/panic. Enter
     around guest handler/filter invocation; if already active (nested guest
     dispatch from inside a handler/filter, including recursive synthetic
     `RaiseException` or a handler fault re-entering the OS shim), do not
     invoke guest handlers/filters; return the fail-safe search disposition.
   - Decrement on all normal returns; do not hold the guard across unrelated
     host work. Note the OS-unwind edge in Section 5.4 as a documented
     limitation/owner decision.

3. **VEH disposition mapping**
   - `EXCEPTION_CONTINUE_EXECUTION` (-1): stop guest chain and return -1 to the
     OS (real exceptions) / return to the synthetic caller (synthetic).
   - `EXCEPTION_CONTINUE_SEARCH` (0): continue to next guest VEH handler; if
     exhausted return 0 to OS so guest frame SEH runs / return to synthetic
     caller with no further dispatch.
   - `EXCEPTION_EXECUTE_HANDLER` (1) or any other value: not a documented VEH
     return disposition; treat fail-safe as `EXCEPTION_CONTINUE_SEARCH`
     (continue chain, and 0 outward if exhausted). This intentionally corrects
     existing synthetic code's break-on-1 behavior to the documented VEH
     contract.

4. **Unhandled-filter disposition mapping** (only when invoked through the host
   top-level filter shim with real OS pointers):
   - `EXCEPTION_CONTINUE_EXECUTION` (-1): return -1 to the OS; OS may use
     modified context per public filter contract.
   - `EXCEPTION_CONTINUE_SEARCH` (0): return 0 to the OS (normal
     `UnhandledExceptionFilter` default behavior).
   - `EXCEPTION_EXECUTE_HANDLER` (1): return 1 to the OS (execute associated
     handler/usually termination).
   - Any other value: fail-safe return 0 (`EXCEPTION_CONTINUE_SEARCH`) rather
     than inventing behavior.
   - Non-continuable exceptions: the OS enforces non-continuable behavior for
     real exceptions; Phase 1 does not synthesize `EXCEPTION_NONCONTINUABLE_EXCEPTION`
     in the synthetic RaiseException path (documented limitation/D2).

5. **Unhandled-filter dispatch table**

   | Fault/RIP and guest state | Behavior |
   | --- | --- |
   | RIP not in a registered guest module span (host/external/unknown) | Never call guest filter; call saved previous host filter if non-null with the same pointers and return its result; if none, return `EXCEPTION_CONTINUE_SEARCH` (0) so OS default behavior applies. |
   | Guest RIP; no active `KernelContext` on faulting thread | Guest filter state unavailable; chain previous host filter/default (0), never race with another context's filter. |
   | Guest RIP; active context configured but stored filter is 0 (guest cleared/default) | Do not call guest filter and do not call previous host filter; return 0 (documented default `UnhandledExceptionFilter` path). |
   | Guest RIP; active context never called `SetUnhandledExceptionFilter` | No guest top-level filter replaced the host one; chain previous host filter if any, else return 0. |
   | Guest RIP; stored filter nonzero; reentrant dispatch guard active, stack overflow, or invalid pointers | Do not call guest filter; fail-safe return 0 (no recursive dispatch). |
   | Guest RIP; stored filter nonzero; normal | Enter host TLS guard, reentrancy guard, call guest filter with real `EXCEPTION_POINTERS*`, map its result per Section 5.5(4), restore TLS; no HLE termination. |

   Add a `configured: AtomicBool` field to `KernelContext` (initialized false,
   set true on every successful `SetUnhandledExceptionFilter` HLE call with an
   active context, including setting the filter to 0) alongside the existing
   atomic filter pointer so cleared vs never-set semantics are distinguishable.
   Add a panic-free helper (`try_with` + `try_borrow`, no `Arc` clone, no
   unwrap/lock) to read `(filter, configured)` from the active context for the
   fault path. `win64_set_unhandled_exception_filter` keeps its existing
   return-previous/active-context/trace semantics (with trace gating fixed to
   the capped exception category); `win64_unhandled_exception_filter` stub
   remains unchanged for compatibility.

### 5.6 Guest VEH chain helper (synthetic and real)

- Snapshot the lock-free registry into a fixed stack array; no heap, no lock,
  no formatting.
- If empty, return search/no-op.
- For each handler in documented order:
  - enter `GuestTlsExecScope`;
  - call handler as `unsafe extern "win64" fn(*mut ExceptionPointers) -> i32`
    with the stack synthetic `ExceptionPointers` or the OS pointer;
  - if disposition is -1, stop and return -1 to the OS shim (or synthetic
    caller stop); otherwise continue;
  - no disposition is returned directly to the OS for non-VEH values.
- Do not hold any lock during handler calls; handler calls to
  `Add/RemoveVectoredExceptionHandler` and other HLE APIs work normally (writer
  mutex only in registration APIs, not held by dispatch). Snapshot semantics
  remain valid if a handler removes itself/another handler.

### 5.7 Host OS shims and guard API

Add public `HostExceptionDispatchGuard` (Windows x64:

- `install()` installs:
  1. the host VEH shim with `AddVectoredExceptionHandler(0, shim)` (tail
     placement so the app's existing `DiagnosticVehGuard` registered First runs
     first); and
  2. the host unhandled-filter shim via `SetUnhandledExceptionFilter(shim)`,
     saving the returned previous host filter in guard state;
- uses reference-counted process-wide state behind a normal-path mutex so
  overlapping guards share one OS installation and only the last Drop removes
  the VEH handle and restores the previous host filter. OS registration failure
  (for example NULL VEH handle) is handled without panic; Drop cleans only what
  was installed. Installation/Drop are not exception path and may lock; dispatch
  path never locks.
- Do not emit logs/allocations/formatting from either OS shim. Never call
  `record_hle_call` from the OS shim; preserve existing diagnostic VEH logs and
  fault counters/caps unchanged.

Non-Windows / non-x86_64 targets: `HostExceptionDispatchGuard` is a no-op type
with no-op `install()`/Drop, no OS FFI reference, and compiles/tests on Linux.
Windows x64-only modules/externs use `#[cfg(all(windows, target_arch = "x86_64"))]`
with existing repo FFI style (`extern "system"` linking `kernel32`; no new
dependency). App imports/re-exports stay thin.

### 5.8 App boot integration and privacy/summary preservation

- In `boot_cli.rs`, in both Init and Entry boot stages, install
  `HostExceptionDispatchGuard` immediately after `DiagnosticVehGuard::install()`
  and keep it in the same scope so it drops before the diagnostic guard on
  scope exit (including existing timeout-leak behavior; no new wait/block on
  guest threads). Diagnostic VEH remains first in OS VEH order and continues to
  count/log guest faults with existing caps and stack guarantee.
- Do not change `BootFaultSummary`, summary JSON field names/order, footer
  format, `record_hle_call` formats expected by existing tests, or fault log
  caps. Diagnostics continue to use stack buffers/atomics only; the new shims
  add no logs/counters/summary fields.
- Existing HLE exception-family trace calls (`RaiseException`,
  `RaiseFailFastException`, `AddVectoredExceptionHandler`,
  `RemoveVectoredExceptionHandler`, `SetUnhandledExceptionFilter`) stay behind
  `hle_trace_stderr_enabled()`/`should_trace_capped(HleTraceCategory::Exception)`
  before formatting or recording; fix the currently uncapped registration/set
  trace sites to use the shared capped category and preserve the exact
  `RaiseException` line format/budget behavior. Disabled tracing performs no
  formatting/recording/extra atomics; enabled tracing is bounded and resettable
  by `clear_hle_trace`.

## 6. Phase/size assessment, stop branch, and owner decisions

### 6.1 Size assessment

Phase 1 as designed is a substantial but coherent single Author slice across
`nyxia-hle` and a small `nyxia-app` wiring change: new exception dispatch module
(types, lock-free registry, shims, TLS helper integration), lock-free span
lookup addition, `KernelContext` filter-configured state/read helper, migration
of synthetic `RaiseException`, test harnesses, and boot wiring. It is larger
than a one-file bug fix but smaller than a new subsystem; no Gantry/D3D12
changes are required. The safe minimal first slice is Phase 1 as scoped here
(VEH registration/dispatch + real OS pass-through VEH shim + post-SEH host
filter shim + synthetic tests and isolated real OS tests). If implementation or
review finds the OS shim/child test too risky for one slice, split into:
- **Phase 1a:** lock-free registry, lock-free span lookup, TLS entry guard,
  shared dispatch helper, synthetic `RaiseException` migration and all
  cross-platform/unit tests (no OS shim installed yet);
- **Phase 1b:** host OS VEH/unhandled-filter shims, app boot wiring, isolated
  child-process real OS tests.
Do not ship a partially wired OS shim without its tests; do not fake synthetic
context resume.

### 6.2 STOP / escalation branch

Stop before adding behavior if any of these occurs:

- Public documentation cannot justify a needed disposition, context mutation,
  or handler ordering; do not guess.
- Windows OS behavior for pass-through `EXCEPTION_POINTERS`/`CONTINUE_EXECUTION`
  or filter invocation differs from the documented contract in a way requiring
  undocumented context/register/stack manipulation.
- Host shim integration would require disassembly/code-byte reads, title data,
  private runtime behavior, or modifying guarded guest `CONTEXT` fields beyond
  documented pass-through.
- Real OS child tests cannot be made deterministic/safe without relying on
  undocumented process or unwinder behavior; record privacy-safe failure
  categories, revert/retain only tested safe portions, and escalate.
- Any change would expand into #158 descriptor-handle validation or #166
  hardening.

On stop: record privacy-safe categories only, keep only public-contract-grounded
tested changes, open/escalate owner decision, make no #158 advancement promise.

### 6.3 Owner decisions required

- **D1 (Phase 1 scope):** approve the minimal documented slice in Section 2/5,
  including real OS VEH and post-SEH unhandled-filter shims and app boot guard
  installation, with synthetic and isolated child-process tests only.
- **D2 (synthetic `RaiseException` limitation):** accept `ContextRecord = null`,
  `ExceptionAddress = 0`, VEH-only/no-SEH/no-UEF dispatch, and no resume/
  noncontinuable emulation in Phase 1; or authorize a later phase to route HLE
  `RaiseException` through real OS exception dispatch / captured context with
  its own semantics and tests.
- **D3 (vectored continue handlers):** confirm deferred `AddVectoredContinueHandler`/
  `RemoveVectoredContinueHandler` exports and post-SEH continue dispatch remain
  out of this slice; if needed, authorize a separate documented slice.
- **D4 (unhandled filter context scope):** confirm Phase 1 keeps per-`KernelContext`
  filter storage and only dispatches it when that context is active on the
  faulting thread; no process-global mirror for context-less guest threads unless
  separately approved.
- **D5 (HLE stubs):** confirm `UnhandledExceptionFilter` HLE stub,
  `RaiseFailFastException` no-op, and `DebugBreak` no-op remain unchanged.
- **D6 (unwind edge):** confirm Phase 1 reentrancy fail-safe is acceptable for
  guest handlers that fault/unwind across host shim frames, and authorize a
  later `.seh_proc`/unwind TLS phase only if observed/proven necessary.
- **D7 (live probing):** synthetic acceptance does not require live title
  probing; if the owner wants a post-change scratch probe, report privacy-safe
  categories only and make no #158 boundary claim absent independent proof.
- **D8 (no-bridge fallback):** confirm Phase 1 host shims fail closed for
  guest-TLS dispatch when the Windows x64 Slot-0 bridge/swap frame is
  unavailable, rather than adding a separate non-bridge TLS rescue path; any
  future support for no-bridge guest TLS requires a separate documented slice.

## 7. File-touch matrix

| File | Planned permanent changes |
| --- | --- |
| `designs/guest-exception-dispatch-plan.md` | This plan plus privacy-safe Author addendum (gate results/categories, no raw logs/addresses/counts in repo beyond privacy-safe category text). |
| `crates/nyxia-hle/src/exception_dispatch.rs` (new) | Public documented x64 ABI types/constants/offset assertions; lock-free VEH registry (seqlock slots, writer mutex, snapshot dispatch); per-thread reentrancy guard; lock-free module lookup calls; shared VEH/UEF dispatch helpers; `HostExceptionDispatchGuard` and Windows x64 host shims (TLS guard, real-pointer pass-through, stack-overflow/null fail-safe, previous-filter chain/restore); synthetic RaiseException helper; unit tests for pure helpers if placed here. |
| `crates/nyxia-hle/src/lib.rs` | Add `pub mod exception_dispatch;` and thin re-exports of guard/constants/types as needed. |
| `crates/nyxia-hle/src/win32_extra.rs` | Remove local VEH registry/types and mutex/Vec handling; delegate `win64_add/remove_vectored_exception_handler` to lock-free registry; delegate `win64_raise_exception` to shared synthetic helper preserving bounded args/trace format/gating/caps; keep `RaiseFailFastException` no-op/trace; no new exports (`AddVectoredContinueHandler` intentionally absent). |
| `crates/nyxia-hle/src/kernel.rs` | Add `unhandled_exception_filter_configured: AtomicBool` initialization/update in `win64_set_unhandled_exception_filter`; panic-free active-context filter-state read helper; fix SetUnhandled trace gating to capped exception category; keep `win64_unhandled_exception_filter` stub/export behavior unchanged. |
| `crates/nyxia-hle/src/seh.rs` | Add fixed atomic seqlock span snapshot updated under existing span mutex on register/remove/drop; add lock-free `lookup_module_base_for_pc_for_exception`; preserve existing public `lookup_module_base_for_pc` semantics with locked fallback; overflow/removal safety; tests for lock-free lookup/overflow if unit tests located here. |
| `crates/nyxia-hle/src/tls_bridge.rs` | Add host TLS entry/restore guard (exact gs pointer + `in_guest` save/restore, no-op off Windows x64) and tests; preserve existing bridge/GuestTlsExecScope semantics. |
| `crates/nyxia-hle/src/tls.rs` | Add crate-internal `read_gs_tls_pointer` wrapper for the guard; no public API/behavior change. |
| `crates/nyxia-hle/src/trace.rs` | No production change expected: reuse `HleTraceCategory::Exception` and existing caps; add tests only if trace gate/cap coverage lives here. |
| `crates/nyxia-hle/tests/guest_exception_dispatch_tests.rs` (new) | Serialized cross-platform synthetic tests for registry ordering/removal/capacity/snapshot/concurrency, synthetic `RaiseException` dispositions/args/reentrancy, filter set/clear/configured helpers, shared UEF/VEH dispatch mapping with fabricated `EXCEPTION_POINTERS` and synthetic spans, trace gating/caps, non-Windows no-op guard. |
| `crates/nyxia-hle/tests/win32_tail_tests.rs` | Keep existing export/VEH argument test passing; adjust/add assertions for documented synthetic context-null limitation or removal cleanup only if needed (no existing expectation broken). |
| `crates/nyxia-hle/tests/live_boot_tests.rs` | Add Windows x64-gated isolated child-process tests using existing synthetic `PeBuilder`/`.pdata` patterns: real guest breakpoint/illegal-instruction delivered to registered guest VEH with genuine non-null record/context and `CONTINUE_EXECUTION` modified-`Rip` landing; VEH `CONTINUE_SEARCH` then guest `.pdata` SEH handles and filter not called; real unhandled guest breakpoint post-SEH filter `CONTINUE_EXECUTION` landing; remove/unregister and TLS restoration checks; synthetic module span lock-free/overflow tests. |
| `crates/nyxia-hle/tests/sync_diag_tests.rs` | Verify existing exception trace caps/disabled silence remain; add capped/disabling tests for changed registration/set trace gates if needed. |
| `crates/nyxia-hle/tests/pe_and_kernel_tests.rs` | Preserve `SetUnhandledExceptionFilter` get/set and `UnhandledExceptionFilter` stub assertions; add filter state/chain tests only if not already covered by new dispatch tests. |
| `crates/nyxia-app/src/boot_cli.rs` | Import/install `HostExceptionDispatchGuard` after `DiagnosticVehGuard::install()` in Init and Entry scopes (ordering comment); preserve diagnostic VEH/counters/caps/summary/tests; no schema changes. |
| `crates/nyxia-app/src/boot_summary.rs` | No production change expected; existing schema/footer tests retained. |
| `nyxia-d3d12`, `nyxia-vfs`, `nyxia-os`, Gantry, `AGENTS.md`, `README.md` | No changes; no pinned test counts added to docs. |

## 8. Invariants and failure modes

- **I1 Public-contract only:** every behavior maps to a named public Win32 x64
  doc/header contract (Section 3.1). No title data, disassembly, code-byte
  reads, undocumented layouts, context synthesis/mutation beyond documented
  pass-through, or driver/handle guessing.
- **I2 Exception-path safety:** OS shims and shared dispatch do no heap
  allocation, no mutex/lock acquisition, no formatting/logging, no panic/unwrap,
  no unwinding, and no blocking. Fixed stack arrays and atomic/seqlock reads
  only; stack frame bounded for diagnostic `SetThreadStackGuarantee` budget;
  stack overflow fails safe before handler dispatch.
- **I3 Untrusted pointer safety:** OS-provided `EXCEPTION_POINTERS` pointers are
  null-checked and only documented fields read; guest-supplied synthetic
  `RaiseException` arguments are bounded to `EXCEPTION_MAXIMUM_PARAMETERS` and
  readability-checked before copy; handler addresses are called only from the
  registry, never dereferenced by HLE; module/RIP gating uses numeric lock-free
  span lookup with checked arithmetic.
- **I4 Disposition correctness:** VEH accepts only documented `-1`/`0` (all else
  search); filter maps documented `-1`/`0`/`1` (unknown fail-safe 0); real OS
  `CONTINUE_EXECUTION` is pass-through only with real OS pointers; synthetic
  path never claims resume/context restoration; non-continuable real exceptions
  left to OS; no HLE termination/dialog/WER.
- **I5 Dispatch order:** diagnostic VEH first and always search; guest VEH shim
  before frame SEH; no unhandled filter call from VEH shim; host top-level
  unhandled-filter shim post-SEH; host/non-guest faults chain previous host
  filter; guest-configured/cleared/unconfigured/no-active-context cases table
  implemented and tested.
- **I6 TLS safety:** host TLS guard saves/restores exact `gs:[0x58]` and
  `in_guest`; host Rust code runs with host TLS; guest handler/filter runs under
  `GuestTlsExecScope` with guest TLS when a swap frame exists; no TLS state
  access when no frame exists; normal return and nested search fail-safe;
  unwind-phase limitation documented/escalated.
- **I7 Concurrency:** registry/span writers serialized only on non-exception
  paths; dispatch lock-free snapshot; torn entries skipped; capacity overflow
  fail-safe (registration NULL/null or dispatch fail-closed); no locks held
  across guest handlers; poisoned writer mutexes recover with `into_inner`;
  process-global test state serialized or isolated in child processes.
- **I8 Preservation/portability:** existing `RaiseException` trace format/caps,
  diagnostic VEH counters/log caps/stack guarantee, boot summary schema/order,
  existing tests, and Linux/cross-platform builds remain intact. New OS
  FFI/shims are `cfg(all(windows, target_arch = "x86_64"))`; non-Windows guard is
  no-op and registry/synthetic path neutral.
- **I9 Privacy/cleanliness:** no raw addresses, module names/RVAs, raw logs,
  title/studio names, machine paths, session IDs, or pinned test counts in
  repo/tests/PR text; raw probe logs (if any) stay only in OS temp with scratch
  prefix and are never committed; all temporary edits reverted before final
  diff; privacy scan 0 hits.
- **I10 Scope separation:** no #158 boundary claim or descriptor logic change;
  no #166 hardening change; no title-specific behavior.

## 9. Formal soundness checklist (Author verifies before PR)

- [x] Documented ABI types/offset assertions compile; only documented
      `EXCEPTION_RECORD`/`CONTEXT.Rip` fields read; OS pointers passed through
      unchanged; null/invalid pointer cases fail safe.
- [x] Lock-free VEH registry ordering (`First` newest-first, `First==0`
      oldest-first), handle/removal/capacity/NULL behavior, snapshot semantics,
      bounded seqlock retry, and torn-slot fail-safe covered by tests.
- [x] Lock-free module span lookup covers insert/remove/drop/overflow/concurrent
      lookup, closes concurrent removal with a table-generation check, preserves
      existing public lookup behavior/test outcomes, and never takes a lock on
      the exception path.
- [x] VEH shim guest-RIP gating, stack-overflow/null fail-safe, disposition
      mapping, reentrancy guard, and no-filter-from-VEH rule verified by tests.
- [x] Unhandled-filter shim guest-RIP/host-RIP, configured/cleared/unconfigured,
      absent active context, previous host filter chain/restore, lifecycle
      install/restore ordering without observing an unpublished/cleared previous
      filter, previous-filter reentrancy/stack-overflow guard, disposition
      mapping, and real OS post-SEH interception verified by tests; no HLE
      termination/dialog behavior added.
- [x] TLS entry guard restores `gs:[0x58]`/`in_guest` through the current swap
      frame and refreshed `guest_tls_ptr` (in-place table replacement and new
      swap-frame installation), fails closed for null host pointer or
      bridge-unavailable no-frame fallback without TLS initialization on the
      fault path, preserves host Rust TLS, and is tested for synthetic/real
      refresh + SEH paths and non-Windows no-op guard.
- [x] Synthetic `RaiseException` shares helper without heap/mutex clone; bounded
      readable arguments; documented null-context/no-resume limitation tested;
      trace format/gating/caps unchanged.
- [x] Reentrancy/fault tests show nested guest dispatch is skipped fail-safe;
      no panic/abort in shims under null/invalid/unknown inputs.
- [x] Trace gating/caps and diagnostic fault counters/summary schema/caps remain
      unchanged; disabled trace emits nothing; enabled trace bounded/reset.
- [x] Full local gate passes (fmt/doc/check/test/release build/smoke/privacy
      scan) under lock protocol; no new dependencies; cross-platform CI jobs
      are verified on the opened PR.
- [x] Privacy review confirms no prohibited strings, raw evidence, or pinned
      test counts; all scratch/temporary files absent from final diff; #158/#166
      untouched and no advancement claim.

## 10. Synthetic test matrix (synthetic values only)

### 10.1 Pure/unit and synthetic HLE tests (all targets)

1. **ABI/layout:** compile-time offsets/sizes for `EXCEPTION_RECORD`,
   `EXCEPTION_POINTERS`, `CONTEXT.Rip`; disposition constants; null/invalid
   pointer validation helpers return fail-safe without dereference.
2. **VEH registry:** nonzero handler registration returns nonzero unique handle;
   zero handler returns 0; `First` nonzero ordering (newest first), `First==0`
   ordering (oldest first), mixed ordering; remove returns nonzero, unknown/null
   remove returns 0; removed handler excluded; re-register after removal; full
   capacity returns 0 without corrupting existing handlers; concurrent
   register/remove during dispatch snapshot never calls zero/torn handler and
   leaves existing entries usable; writer lock recovery if poisoned.
3. **Synthetic RaiseException:** record code/flags/arguments copied; null
   argument pointer => 0 parameters; count clamped to documented maximum;
   unreadable argument pointer fails safe to 0 parameters; `CONTINUE_SEARCH`
   continues to later handlers; `CONTINUE_EXECUTION` stops chain and returns to
   caller; `EXCEPTION_EXECUTE_HANDLER`/unknown treated as continue search per
   documented VEH contract; removal excludes handler; context pointer is null
   and no resume/context modification is claimed.
4. **Reentrancy/snapshot:** handler calling synthetic `RaiseException` nested
   dispatch skips recursion; handler removing itself/another during dispatch
   follows snapshot semantics and next dispatch reflects removal; handler
   calling an HLE API (registration/removal) does not deadlock.
5. **Host shim gating/mapping (internal dispatch helper with fabricated stack
   `EXCEPTION_POINTERS` and synthetic registered module span):** host RIP =>
   search and no guest call; guest RIP => handlers receive identical pointer
   with non-null record/context; null info/record/context => search;
   stack-overflow code => search; empty registry => search; multiple handlers
   search-to-next; -1 stops/returns -1; 1/unknown continues; reentrant skip.
6. **Filter API and shim mapping:** `SetUnhandledExceptionFilter` HLE returns
   previous stored pointer and tracks configured state (including clearing to
   0); unconfigured vs configured-zero semantics; active-context helper absent
   behavior; fabricated guest-RIP filter dispatch mappings (-1/0/1/unknown and
   pointer identity so context edits remain visible); host-RIP calls previous
   filter and propagates its result; previous null returns 0; guest filter not
   called for host RIP/no context/unconfigured/reentrant/stack overflow/null
   pointers; filter removal via clear excludes future guest calls.
7. **Trace tests:** existing `RaiseException`/`RaiseFailFastException` lines and
   exception budget/cap behavior retained; `AddVectoredExceptionHandler`,
   `RemoveVectoredExceptionHandler`, `SetUnhandledExceptionFilter` lines emit
   nothing when disabled and are bounded/shared-capped when enabled; clear
   resets; no new host-shim logging.
8. **Cross-platform no-op:** `HostExceptionDispatchGuard::install/drop` compiles
   and is a no-op on non-Windows; registry/synthetic dispatch tests pass on
   Linux; no Windows FFI symbols are referenced off Windows x64.
9. **Existing regression assertions:** existing `win32_tail_tests` export
   resolution/VEH argument test, `pe_and_kernel_tests` filter/stub assertions,
   `sync_diag_tests` exception caps, `live_boot_tests` SEH/TLS tests, and app
   boot/VEH/summary tests remain green.

### 10.2 Windows x64 isolated child-process integration tests (synthetic PE only)

Use the existing child-process test pattern (spawn current test executable with
a private test marker/env, run the child body, assert child exit status in
parent) to contain process-global OS VEH/filter state and crash risk; tests use
only synthetic guest PE fixtures built in temp dirs and public Win32 ABI:

10. **Real guest VEH `CONTINUE_EXECUTION`:** synthetic guest fixture executes a
    real trap/illegal instruction inside its registered module span; a guest VEH
    handler registered through the HLE export observes genuine non-null
    `EXCEPTION_POINTERS`/`EXCEPTION_RECORD`/`CONTEXT` with documented exception
    code and guest-module RIP, rewrites `Context.Rip` to a synthetic guest
    landing pad through the documented `CONTEXT` layout, returns
    `EXCEPTION_CONTINUE_EXECUTION`; child asserts landing code runs and returns a
    success sentinel; confirms real OS context pass-through/resume and TLS
    restoration. Remove handler and verify a subsequent dispatch does not call
    it (with safe landing/SEH fallback or guarded test).
11. **Real guest VEH `CONTINUE_SEARCH` -> guest frame SEH:** guest VEH handler
    returns `EXCEPTION_CONTINUE_SEARCH`; guest `.pdata` frame-based SEH catches
    the real exception and returns landing/success sentinel; assert guest VEH
    called, SEH called, observed disposition order documented, and registered
    unhandled filter was not invoked at VEH stage.
12. **Real unhandled filter post-SEH `CONTINUE_EXECUTION`:** no guest VEH/SEH
    catcher; guest calls HLE `SetUnhandledExceptionFilter` with a handler; guest
    executes trap instruction; host top-level shim receives real
    `EXCEPTION_POINTERS` after frame SEH search fails, calls guest filter, helper
    validates it, rewrites `Context.Rip` to guest landing pad, returns -1; child
    asserts landing success sentinel; confirms post-SEH ordering and real
    context continuation. If shim were broken the child would terminate and the
    parent fails cleanly (no suite-wide crash).
13. **Lock-free span lookup/live TLS:** insert/remove/overflow synthetic module
    spans with concurrent dispatch lookups; Windows x64 guest-handler TLS test
    observes guest `gs:[0x58]`/TLS slot inside handler and host `gs:[0x58]`/Rust
    thread-local restored after handler/filter return and after synthetic
    `RaiseException`.

## 11. Local verification gate and privacy plan (Windows PowerShell 5.1)

PowerShell 5.1 lacks `&&`/`||`: run commands one per line, check
`$LASTEXITCODE`/`$?` after each and exit with an explicit failure block; prepend
the MSVC Rust toolchain and Vulkan SDK `bin` directories to `PATH` as required;
use the shared Cargo target cache rather than per-worktree target directories.
Acquire `cpu-heavy.lock` atomically before any `cargo build`/`check`/`test`/`doc`
and release in a `finally` block; acquire `heavy.lock` atomically before any GPU
smoke/probe and release in `finally`; run at most one GPU process at a time;
set `VK_LOADER_LAYERS_DISABLE=~implicit~` for validation if implicit layers
interfere.

Required gate (from repository root; each command must exit 0):

```powershell
cargo fmt --all -- --check
$env:RUSTDOCFLAGS = '-D warnings'
cargo doc --workspace --no-deps
cargo check --workspace --all-targets
cargo test --workspace
cargo build --release -p nyxia-app --locked
# under heavy.lock (with validation layer environment if needed):
# run the release nyxia-app executable with --smoke --device 0 --validation
python -I tools/privacy_scan.py --self-test
python -I tools/privacy_scan.py .
```

Expected results: formatting, rustdoc-with-warnings, check, all tests, and
release build pass; release smoke with `--device 0 --validation` reports
`validation_errors=0`; privacy self-test passes and repository scan reports
`RESULT PASS` with 0 hits. Never pin exact test counts in `AGENTS.md` or
`README.md`; live counts belong only in PR descriptions/release notes.

Privacy-safe reporting: raw logs (if any scratch probe is run) stay only in the
OS temp directory with a `nyxia-` scratch prefix; never copy raw logs, addresses,
module names/RVAs, title/archive/studio names, machine paths, or session IDs into
the repository, issue, commit, PR body, or tests. Report only privacy-safe
categories: gate pass/fail, release smoke `validation_errors=0`, privacy scan 0
hits, synthetic test coverage categories, and optional live probe status
(category-only; zero host/external faults and zero guest access violations
required; no claim that issue #158's boundary advanced unless independently
proven).

## 12. Privacy-safe PR evidence lines and Author addendum

Author fills live results in PR body (no pinned counts in repo docs):

- `Closes #164`
- `Demo:` summary of synthetic tests and, if run, privacy-safe live probe
  categories (no #158 clearance claim; no raw values)
- `Visual: N/A` (no rendering/GUI behavior change; release smoke validation
  still required)
- `Reuses:` existing `DiagnosticVehGuard` ordering/fault caps, `tls_bridge`
  swap frame/`GuestTlsExecScope`, `seh.rs` `.pdata`/span registry, `trace.rs`
  exception trace category/caps, Windows x64 synthetic PE/SEH test harnesses
- `Removes:` mutex/Vec guest VEH registry allocation path and uncapped
  exception-registration trace calls; temporary/scratch edits if any (state
  explicitly)

Post-implementation addendum (Author appends privacy-safe only): files touched,
public contract mapping confirmed, test categories passed, gate/smoke/privacy
results, deferred decisions D1-D8 disposition, and confirmation that no
title/private data, raw logs/addresses/module names/RVAs/machine paths/session
IDs/pinned test counts entered the repo and that #158/#166 were untouched.

### 12.1 Author post-implementation addendum

**Files touched**

- `crates/nyxia-hle/src/exception_dispatch.rs` (new): documented x64 ABI
  types/constants with compile-time layout assertions, lock-free fixed VEH
  registry with seqlock slots and writer mutex, per-thread reentrancy guard,
  shared VEH/UEF dispatch helpers, synthetic `RaiseException` helper, Windows
  x64 host VEH/post-SEH unhandled-filter shims with cached previous-filter
  chain/restore, reference-counted `HostExceptionDispatchGuard`, and non-Windows
  no-op guard.
- `crates/nyxia-hle/src/lib.rs`: module declaration and thin public re-exports.
- `crates/nyxia-hle/src/win32_extra.rs`: removed local mutex/Vec VEH registry
  and layout duplicates; Add/Remove VEH now delegate to the lock-free registry;
  synthetic `RaiseException` delegates to the shared helper; traces use the
  shared capped Exception category; `RaiseFailFastException` no-op/trace and
  `DebugBreak` no-op preserved; no new exports added.
- `crates/nyxia-hle/src/kernel.rs`: per-context `configured` atomic updated by
  `SetUnhandledExceptionFilter`, panic-free active-context filter-state read
  helper, capped Exception trace gate for the set trace; existing HLE
  `UnhandledExceptionFilter` stub and previous-value/return semantics preserved.
- `crates/nyxia-hle/src/seh.rs`: fixed atomic seqlock span snapshot updated on
  register/remove/drop, lock-free fail-closed exception-path lookup, locked
  fallback preserving public `lookup_module_base_for_pc` behavior.
- `crates/nyxia-hle/src/tls.rs`, `crates/nyxia-hle/src/tls_bridge.rs`: internal
  `read_gs_tls_pointer` wrapper, shared `VirtualQuery` region helper, and
  `HostTlsEntryGuard` saving/restoring exact `gs:[0x58]` and `in_guest`
  (no-op off Windows x64) with unit tests; existing bridge and
  `GuestTlsExecScope` semantics unchanged.
- `crates/nyxia-app/src/boot_cli.rs`: installs `HostExceptionDispatchGuard`
  after `DiagnosticVehGuard::install()` in both Init and Entry scopes, dropping
  before the diagnostic guard; diagnostic VEH handler, counters, caps, stack
  guarantee, summary schema/footer, and existing tests unchanged.
- Tests: new `crates/nyxia-hle/tests/guest_exception_dispatch_tests.rs`,
  isolated Windows x64 synthetic-PE child-process tests in
  `crates/nyxia-hle/tests/live_boot_tests.rs`, filter-state assertions in
  `crates/nyxia-hle/tests/pe_and_kernel_tests.rs`, and exception-family trace
  gating/cap/reset coverage in `crates/nyxia-hle/tests/sync_diag_tests.rs`;
  existing `win32_tail_tests.rs` export/VEH tests remain green.
- `designs/guest-exception-dispatch-plan.md`: plan plus this addendum.

**Public contract mapping confirmed**

- Documented `EXCEPTION_RECORD`/`EXCEPTION_POINTERS`/`CONTEXT` prefix layouts
  (`Rip` offset), Win32 exception dispositions, `AddVectoredExceptionHandler` /
  `RemoveVectoredExceptionHandler` `First` ordering and NULL failure,
  `SetUnhandledExceptionFilter` previous-filter/restore and post-SEH invocation,
  and real OS `CONTINUE_EXECUTION` context resumption through the unchanged
  OS-provided `EXCEPTION_POINTERS*` all behaved as documented in synthetic and
  isolated real-OS tests.
- No undocumented context/register/stack manipulation, no code-byte reads or
  disassembly, and no stop-condition escalation was required.
- The synthetic `RaiseException` path keeps the explicit Phase 1 limitation:
  `ContextRecord = null`, `ExceptionAddress = 0`, VEH-only dispatch, and no
  resume/SEH/UEF/non-continuable emulation.

**Implementation notes / deviations**

- `RemoveVectoredExceptionHandler` now emits a capped Exception-category trace
  line (`RemoveVectoredExceptionHandler(handle=... ) -> 0/1`) matching the
  plan's exception-family trace requirement; previously it had no trace line.
  `AddVectoredExceptionHandler` and `SetUnhandledExceptionFilter` keep their
  existing line formats but now use `should_trace_capped(HleTraceCategory::Exception)`
  instead of the uncapped stderr flag. `RaiseException` and
  `RaiseFailFastException` line formats are unchanged.
- `HostTlsEntryGuard` also clears and restores `in_guest` when a swap frame
  exists with `gs:[0x58]` already equal to `host_tls_ptr` but `in_guest != 0`
  (placeholder swap-frame edge), so host Rust TLS context is unambiguous and
  `GuestTlsExecScope` nested inside the shim restores host TLS on return.
- Host shims fail closed (search/default) when the Windows x64 Slot-0
  bridge/swap frame is unavailable; no non-bridge TLS rescue path was added
  (D8).

**Test categories passed**

- Cross-platform synthetic: ABI/layout; VEH ordering/removal/re-register/
  capacity/zero/NULL; safe registry access from handlers; concurrent
  register/remove during dispatch snapshot; nested synthetic reentrancy and
  self-removal snapshot semantics; synthetic arguments (null/clamp/readability)
  and disposition mapping; vectored dispatch guest/host RIP gating, pointer
  identity, stack-overflow/null fail-safe, mapping, reentrancy; lock-free span
  insert/remove/drop/overflow fallback/concurrent dispatch; filter state
  configured/cleared/unconfigured/no-context/per-thread isolation, disposition
  mapping, pointer identity/context edits, previous filter chain/propagation,
  stack-overflow/null/reentrant fail-safe; guard install/drop overlap and
  deferred vectored-continue export absence.
- Isolated Windows x64 real-OS child processes using synthetic PE fixtures:
  real guest VEH handler receiving genuine non-null `EXCEPTION_POINTERS`/
  `EXCEPTION_RECORD`/`CONTEXT` with breakpoint code and guest-module RIP,
  modifying `Context.Rip` to a landing pad via documented layout and resuming
  on `CONTINUE_EXECUTION`, then handler removal followed by a second trap
  landing through guest `.pdata` SEH without re-invoking the removed handler;
  real guest VEH `CONTINUE_SEARCH` followed by guest `.pdata` SEH handling with
  configured guest unhandled filter not invoked; real post-SEH unhandled-filter
  dispatch after frame SEH search continues, guest filter modifying
  `Context.Rip` and resuming with `CONTINUE_EXECUTION`; synthetic
  `RaiseException` guest-TLS/host-TLS round-trip and null-context/zero-address
  checks; guard reference-counted install/drop restoring the saved previous
  host filter.
- Existing regression coverage: `win32_tail_tests`, `pe_and_kernel_tests`,
  `sync_diag_tests`, `live_boot_tests`, `tls_bridge` unit tests, and app
  boot-probe/VEH/summary tests all pass; trace disabled/enabled/capped/reset
  behavior verified.

**Gate, smoke, privacy results**

- `cargo fmt --all -- --check`: pass.
- `RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps --locked`: pass.
- `cargo check --workspace --all-targets --locked`: pass.
- `cargo test --workspace --locked`: pass with zero failures at bounded local
  test threads (exact live counts recorded in the PR body only).
- `cargo build --release -p nyxia-app --locked`: pass.
- Release `nyxia-app.exe --smoke --device 0 --validation` under `heavy.lock`
  with `VK_LOADER_LAYERS_DISABLE=~implicit~`: exit 0,
  `validation_errors=0`.
- `python -I tools/privacy_scan.py --self-test`: self-test pass; repository
  scan after staging: `RESULT PASS` with 0 hits.

**Owner decisions D1-D8 disposition**

- **D1:** Phase 1 implemented as one slice (lock-free registry/span lookup, TLS
  guard, shared helpers, host shims, boot wiring, synthetic + isolated real-OS
  tests).
- **D2:** Synthetic `RaiseException` limitation kept explicit
  (`ContextRecord = null`, `ExceptionAddress = 0`, VEH-only, no resume/SEH/UEF
  emulation); no fake context restoration.
- **D3:** `AddVectoredContinueHandler`/`RemoveVectoredContinueHandler` exports
  and post-SEH vectored-continue dispatch deferred; no export added.
- **D4:** Per-`KernelContext` unhandled-filter storage kept; dispatch only uses
  the filter of the context active on the faulting thread; no process-global
  mirror.
- **D5:** Existing `UnhandledExceptionFilter` HLE stub, `RaiseFailFastException`
  no-op, and `DebugBreak` no-op unchanged.
- **D6:** Per-thread reentrancy fail-safe accepted for nested/guest-handler
  faults; no `.seh_proc`/unwind TLS phase added.
- **D7:** Synthetic and isolated child-process tests only; no live title probe
  was run and no #158 boundary advancement is claimed.
- **D8:** Host shims fail closed for guest-TLS dispatch when the Windows x64
  Slot-0 bridge/swap frame is unavailable; no separate non-bridge TLS rescue
  path.

**Privacy and scope confirmation**

- No title/private data, raw logs, observed addresses, module names/RVAs,
  machine paths, session IDs, or pinned test counts entered the repository,
  tests, plan, or addendum. Raw smoke/test output stayed only under the OS temp
  directory with a `nyxia-` prefix and is not in the diff. All temporary/scratch
  files are absent from the final diff.
- No new dependencies; no Gantry, `nyxia-d3d12`, `nyxia-vfs`, `nyxia-os`,
  descriptor-heap, or issue #166 changes. Issue #158's boundary is unchanged
  and no advancement is claimed.

### 12.2 Round-2 read-only review fixes

Applied as a focused follow-up commit on the same branch with owner decisions
D1-D8 unchanged:

- **P1 stale TLS pointers across guest callbacks:** `HostTlsEntryGuard` and
  `GuestTlsExecScope` now restore through the current TEB swap frame and its
  current `guest_tls_ptr`/`host_tls_ptr` instead of pointers captured before
  guest callbacks run. This handles in-place static-TLS table replacement that
  frees the old table buffer and refresh paths that install a new swap frame;
  the guard also avoids writing `in_guest` to a superseded frame and retains a
  host-pointer fallback if no frame remains. Restore logic performs no
  allocation, locking, or panics. Tests cover in-place table replacement with
  old-buffer drop, new swap-frame installation, and an isolated real-OS
  synthetic-PE child process where a guest VEH handler invokes HLE
  `LoadLibraryA` for a synthetic DLL with static TLS, returns
  `EXCEPTION_CONTINUE_SEARCH`, and the guest frame SEH handler and unwind
  landing both probe the refreshed guest TLS table (preserved old slot and new
  DLL slot) while host TLS remains valid.
- **P2 unhandled-filter lifecycle race:** the host top-level shim now uses an
  explicit INACTIVE/INSTALLING/ACTIVE phase plus installer thread id. The phase
  is marked installing before the OS filter is installed; the captured previous
  filter is published before ACTIVE with release/acquire ordering; a concurrent
  fault on another thread waits during the install window, while a same-thread
  recursive fault during install fails safe to continue-search. The published
  previous filter is intentionally retained after restore (not cleared) so an
  in-flight shim entered just before OS restore still chains the real previous
  filter; the next installation overwrites it. Unit tests cover the state
  resolution and the isolated child guard-refcount test covers repeated
  overlapping/sequential install/drop ordering and previous-filter restore.
- **P2 D8 fail-closed paths:** added tests for a swap frame with null
  `host_tls_ptr` (no `gs:[0x58]`/`in_guest` mutation, `host_tls_usable()`
  false, both host shims return `EXCEPTION_CONTINUE_SEARCH` fail-closed) and
  for the no-frame/bridge-unavailable decision helper (guard unusable, no
  mutation, no TLS initialization on the exception path).
- **Pullfrog follow-ups:** added a module-span table generation counter checked
  around lock-free lookups to close concurrent removal races; applied the
  per-thread reentrancy guard and stack-overflow fail-safe consistently to
  previous-host-filter chaining; switched no-frame exception-path bridge
  availability to a non-initializing `OnceLock::get()` check; added
  cfg-matched dead-code allowances for the non-Windows no-op guard.
- **Round-2 verification:** full local gate passed (formatting, rustdoc with
  warnings denied, workspace check, workspace tests at bounded local threads
  with zero failures, release build from a cleaned release cache), release
  smoke exited 0 with `validation_errors=0`, privacy self-test passed and the
  staged repository scan reported 0 hits. Exact live test counts and the new
  commit head are recorded in PR #169 only. The shared target cache was cleaned
  for a workspace crate whose cached test binaries reflected a newer unrelated
  branch state before the final test run.
- **Privacy/scope confirmation:** no title/private data, raw logs, observed
  addresses, module names/RVAs, machine paths, session IDs, or pinned test
  counts entered the repository, tests, plan, or addendum; no new dependencies;
  D1-D8 scope and limitations preserved; #158/#166 untouched with no #158
  boundary advancement claim.
