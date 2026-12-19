# Guest Worker Thread Fault Recovery Plan (Issue #213)

## Overview

When the host executes a guest entry point via `KernelContext` and `run_guest_entry_catching_faults` (or `LoadedImage::call_entry_u64_catching_faults`), unhandled continuable OS exceptions on guest RIPs on the **main entry thread** are recovered cleanly through the thread's `GuestJumpBuf` landing pad. Today, worker threads spawned via `CreateThread` (and `CreateRemoteThreadEx`, which delegates to `KernelContext::create_thread`) always execute inside the non-catching `run_guest_entry`, leaving their thread-local fault recovery disarmed. An unhandled exception on a guest worker thread therefore bypasses recovery and terminates the entire host process (or leaves the thread handle stuck at `STILL_ACTIVE`).

This plan specifies the minimal, race-free change in `nyxia-hle` to propagate opt-in fault-catching mode to `CreateThread` worker threads while preserving every existing exception-dispatch invariant and non-fault-catching caller contract.

## File Ownership

Author touches only:

- `designs/guest-worker-fault-recovery-plan.md` (this document)
- `crates/nyxia-hle/src/exception_dispatch.rs`
- `crates/nyxia-hle/src/kernel.rs`
- `crates/nyxia-hle/tests/guest_fault_recovery_tests.rs`

Out of scope (zero edits):

- `crates/nyxia-app/*` (existing `call_entry_u64_catching_faults` callers automatically propagate fault-catching mode to workers spawned from guest entry threads)
- `crates/nyxia-d3d12/*`
- `crates/nyxia-hle/src/handles.rs` (`ThreadHandleState` already has `thread_id`, `exit_code`, `finished`, and `done_event`)
- `crates/nyxia-hle/src/win32_extra.rs` (`win64_create_remote_thread_ex` already delegates to `KernelContext::create_thread`)
- `crates/nyxia-hle/src/lib.rs` (not strictly required because `pub mod kernel;` and `KernelContext` are already exported; see optional re-export note below)

---

## 1. Current State Analysis

### Main entry thread (`run_guest_entry_catching_faults`)

In `crates/nyxia-hle/src/kernel.rs`:

- Four `thread_local!` statics govern recovery on the calling thread:
  - `GUEST_EXIT_ENV: Cell<*mut GuestJumpBuf>` — pointer to stack-pinned `GuestJumpBuf` (`rbx..r15`, `rsp`, `rip`, `xmm6..15`, `mxcsr`).
  - `GUEST_EXIT_CODE: Cell<u32>` — exit code recorded by `ExitProcess` / `TerminateProcess`.
  - `GUEST_FAULT_RECOVERY_ARMED: Cell<bool>` — opt-in arming flag (defaults to `false`).
  - `GUEST_FAULT_INFO: Cell<Option<(u32, usize)>>` — `(exception_code, rip)` recorded on recovery.
- `run_guest_entry_catching_faults`:
  - Saves/restores `prev_env`, `prev_armed`, and `prev_fault_info` via `ResetGuard`.
  - Installs `&mut buf`, sets `GUEST_FAULT_RECOVERY_ARMED = true`, clears `GUEST_FAULT_INFO = None`.
  - Enters `GuestTlsExecScope::enter()` and invokes `nyxia_hle_setjmp(&mut buf)`.
  - On recovery, Windows resumes directly at the `setjmp` return site with `rax = 1`. `_exec_scope` drops **first** (restoring host `gs:[0x58]` and `in_guest = 0`), then `GUEST_FAULT_INFO` is read to return `GuestEntryOutcome::Faulted { exception_code, rip }`, and finally `ResetGuard` restores the enclosing thread-local state.
- `run_guest_entry`:
  - Saves/restores `prev_env` and `prev_armed` via `ResetGuard` and explicitly clears `GUEST_FAULT_RECOVERY_ARMED = false` so nested `DllMain` invocations never mis-recover into an outer fault-catching frame.
- `try_recover_unhandled_guest_fault(exception_code, rip, context_ptr)`:
  - Panic-free and lock-free. Checks calling thread's `GUEST_FAULT_RECOVERY_ARMED` and `GUEST_EXIT_ENV`.
  - Validates and rewrites the Win64 `CONTEXT` via `exception_dispatch::write_guest_exit_context` (checks non-null, 16-byte alignment, page writability via `VirtualQuery`, `CONTEXT_AMD64 | CONTEXT_CONTROL | CONTEXT_INTEGER`, and full `Win64RecoveryContext` writability when `CONTEXT_FLOATING_POINT` is set; sets `rax = 1`, clears `EFLAGS_TF | EFLAGS_DF`, preserves `ContextFlags`, segment selectors, and debug registers).
  - Writes `Some((exception_code, rip))` into the calling thread's `GUEST_FAULT_INFO`.

In `crates/nyxia-hle/src/exception_dispatch.rs`:

- `host_vectored_exception_shim` (tail VEH) enters `HostTlsEntryGuard::enter_for_host()`, checks `host_tls_usable()`, and runs `dispatch_vectored_exception`: skips invalid pointers, `EXCEPTION_STACK_OVERFLOW`, non-guest RIPs, and reentrant dispatch, then invokes registered guest VEH handlers in documented order (`First` newest-first, then tail oldest-first).
- `host_unhandled_exception_filter_shim` (installed with `SetUnhandledExceptionFilter`) enters `HostTlsEntryGuard::enter_for_host()`, checks `host_tls_usable()`, reads the published `previous_filter`, and calls `dispatch_unhandled_exception_filter`:
  1. Rejects null/misaligned/incomplete `EXCEPTION_POINTERS` and `EXCEPTION_STACK_OVERFLOW` (`EXCEPTION_CONTINUE_SEARCH`).
  2. Non-guest (host) RIP chains `previous_filter` (guarded by per-thread `GuestDispatchGuard`) and never calls recovery.
  3. Computes `can_recover = (view.flags & EXCEPTION_NONCONTINUABLE) == 0`.
  4. Reads `active_unhandled_exception_filter_state()` (shared per `KernelContext`, lock-free).
  5. Ordering for guest RIP:
     - Configured non-zero guest UEF runs first inside `GuestTlsExecScope::enter()`. If it returns `EXCEPTION_CONTINUE_EXECUTION` (`-1`), returns `-1` immediately without triggering recovery. Otherwise, if `can_recover && try_recover_unhandled_guest_fault(...)`, returns `-1`. Else returns mapped disposition (`0` or `1`, unknown -> `0`).
     - Configured cleared guest UEF (`0`): if `can_recover && try_recover_unhandled_guest_fault(...)`, returns `-1`; else returns `0` without chaining `previous_filter`.
     - Unconfigured / no active context: if `can_recover && try_recover_unhandled_guest_fault(...)`, returns `-1`; else chains `previous_filter` (guarded).
- `HostTlsEntryGuard::drop` restores `gs:[0x58]` and `in_guest` before returning `EXCEPTION_CONTINUE_EXECUTION` to Windows. When Windows loads the rewritten `CONTEXT` at the `setjmp` return site inside `run_guest_entry_catching_faults`, the outer `GuestTlsExecScope::drop` runs immediately and restores `host_tls_ptr` and `prev_in_guest` (`0`).
- All exception-dispatch shared state (`VEH_SLOTS`, `UEF_PHASE`, `UEF_PREVIOUS_FILTER`) is already lock-free / atomic, and `GUEST_EXCEPTION_DISPATCH_DEPTH` is already `thread_local!`, so concurrent worker faults do not block or interfere with each other.
- `SetThreadStackGuarantee(20_480)` is currently called in `nyxia-app` (`boot_cli.rs` and `runtime.rs`) on the main guest entry thread only; `nyxia-hle` does not call it on `CreateThread` workers yet.

### `CreateThread` worker threads (current gap)

In `crates/nyxia-hle/src/kernel.rs` (`KernelContext::create_thread`):

- Worker closure enters `KernelContext::enter`, calls `enter_guest_static_tls().ok()`, installs `ThreadCleanup`, optionally waits on `start_gate` (`CREATE_SUSPENDED`), calls `sync_active_guest_static_tls()`, invokes `notify_thread_tls(true)` (static PE TLS callbacks via `IMAGE_TLS_DIRECTORY64` / `run_tls_callbacks`), runs `run_guest_entry(|| u64::from(entry(parameter)))`, stores `exit_code`, and drops `ThreadCleanup` (which calls `sync_active_guest_static_tls()`, `notify_thread_tls(false)`, sets `finished = true`, and signals `done_event`).
- Because `GUEST_FAULT_RECOVERY_ARMED` is thread-local (default `false`) and `create_thread` calls `run_guest_entry` unconditionally:
  - Worker threads never arm fault recovery, even when spawned from a thread executing inside `run_guest_entry_catching_faults`.
  - Unhandled `INT 3` / AV on a worker thread causes `try_recover_unhandled_guest_fault` to return `false`, terminating the host process (or leaving `exit_code == STILL_ACTIVE` and waiters deadlocked).
  - `SetThreadStackGuarantee(20_480)` is never called on worker threads.
  - Static TLS `DLL_THREAD_ATTACH` callbacks run outside any recovery frame.
  - There is no shared `KernelContext` slot recording unhandled worker fault metadata.

---

## 2. Design

### 2.1 Shared `GuestFaultInfo` and `KernelContext` fields (`crates/nyxia-hle/src/kernel.rs`)

Add a small plain-data struct in `crates/nyxia-hle/src/kernel.rs`:

```rust
/// Metadata recorded when a guest worker thread recovers from an unhandled exception.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GuestFaultInfo {
    /// Thread ID where the unhandled exception occurred.
    pub thread_id: u32,
    /// OS exception code (e.g. `EXCEPTION_BREAKPOINT` or `EXCEPTION_ACCESS_VIOLATION`).
    pub exception_code: u32,
    /// Faulting instruction pointer (`CONTEXT.Rip`).
    pub rip: usize,
}
```

Add three fields to `KernelContext` (initialized in `KernelContext::new`):

```rust
first_worker_fault: Mutex<Option<GuestFaultInfo>>,
worker_fault_count: AtomicU64,
worker_fault_recovery: AtomicBool,
```

Defaults: `Mutex::new(None)`, `AtomicU64::new(0)`, `AtomicBool::new(false)`.

Add public/internal methods on `KernelContext`:

- `pub fn set_worker_fault_recovery(&self, enabled: bool)` — stores `enabled` with `Ordering::Release`. Allows a host caller to opt in at the context level so threads spawned from nested `run_guest_entry` frames (e.g. `DllMain` during `LoadLibrary`) or pre-entry host code also inherit fault-catching mode.
- `#[must_use] pub fn worker_fault_recovery(&self) -> bool` — loads with `Ordering::Acquire`.
- `#[must_use] pub fn first_worker_fault(&self) -> Option<GuestFaultInfo>` — non-destructive read (matches `exit_code(&self) -> Option<u32>`). Recovers from poisoned mutex via `.unwrap_or_else(|e| e.into_inner())`.
- `#[must_use] pub fn worker_fault_count(&self) -> u64` — loads with `Ordering::Acquire`.
- `fn record_worker_fault(&self, thread_id: u32, exception_code: u32, rip: usize)`:
  - Acquires `first_worker_fault` lock **only on the worker thread's own normal Rust stack after `run_guest_entry_catching_faults` has already returned** (never inside the OS VEH/UEF handler).
  - Sets `*slot = Some(GuestFaultInfo { thread_id, exception_code, rip })` if `slot.is_none()` (first-fault-wins).
  - Calls `self.worker_fault_count.fetch_add(1, Ordering::Release)` while holding the lock so `worker_fault_count() == 0` is always strictly consistent with `first_worker_fault().is_none()`.

No mutex is ever acquired on the exception-dispatch path, eliminating any risk of lock-order inversion or deadlock during OS fault handling.

### 2.2 Per-thread stack guarantee helper (`crates/nyxia-hle/src/exception_dispatch.rs`)

Add `SetThreadStackGuarantee` to the existing `#[cfg(all(windows, target_arch = "x86_64"))] #[link(name = "kernel32")] unsafe extern "system"` block in `crates/nyxia-hle/src/exception_dispatch.rs`, and expose:

```rust
/// Reserve at least 20 KiB of stack headroom on the calling thread for
/// vectored exception handling (Windows x86-64 only; no-op elsewhere).
pub(crate) fn ensure_thread_stack_guarantee() {
    #[cfg(all(windows, target_arch = "x86_64"))]
    {
        const STACK_GUARANTEE_BYTES: u32 = 20_480;
        let mut guarantee = STACK_GUARANTEE_BYTES;
        // SAFETY: `guarantee` is a valid mutable `u32` (`PULONG`) out-parameter.
        unsafe {
            let _ = SetThreadStackGuarantee(&mut guarantee);
        }
    }
}
```

Reusing the existing `kernel32` FFI block keeps Win32 exception FFI consolidated in `exception_dispatch.rs` and avoids duplicating declarations. Ignoring the return value matches existing `nyxia-app` behavior when Windows clamps or declines a guarantee on a tiny explicit stack.

### 2.3 Opt-in propagation into `KernelContext::create_thread` (`crates/nyxia-hle/src/kernel.rs`)

At `create_thread` call time (before spawning the host thread, so `CREATE_SUSPENDED` captures the spawning thread's mode deterministically even if the parent exits `run_guest_entry_catching_faults` before calling `ResumeThread`):

```rust
let catch_faults = self.worker_fault_recovery.load(Ordering::Acquire)
    || GUEST_FAULT_RECOVERY_ARMED
        .try_with(|c| c.get())
        .unwrap_or(false);
```

Check every caller pattern:

1. **Default / non-fault-catching callers** (`worker_fault_recovery == false` and caller not inside `run_guest_entry_catching_faults`): `catch_faults == false`. Execution path is 100% unchanged.
2. **Main thread inside `run_guest_entry_catching_faults`** (including `LoadedImage::call_entry_u64_catching_faults`): `GUEST_FAULT_RECOVERY_ARMED == true` -> `catch_faults == true`. Zero edits needed in `nyxia-app`.
3. **Transitive grandchild workers**: because a fault-catching worker runs inside `run_guest_entry_catching_faults`, `GUEST_FAULT_RECOVERY_ARMED == true` on that worker too, so any child thread it spawns via `CreateThread` / `CreateRemoteThreadEx` also inherits `catch_faults == true`.
4. **Explicit context-level opt-in** (`ctx.set_worker_fault_recovery(true)`): ensures workers spawned from `DllMain` (nested `run_guest_entry`) or pre-entry host code also inherit `catch_faults == true`.
5. **Nested `run_guest_entry` isolation** (when `worker_fault_recovery == false`): `run_guest_entry` temporarily clears `GUEST_FAULT_RECOVERY_ARMED` to `false` and restores it on return, preserving existing isolation semantics.
6. **`run_guest_entry_catching_faults` itself does NOT mutate `KernelContext::worker_fault_recovery`**: avoids cross-thread races when multiple threads share a `KernelContext` and preserves nested `run_guest_entry` isolation.

### 2.4 Worker trampoline lifecycle, TLS attach/detach, and signaling

Extend `ThreadCleanup` with `skip_tls_detach: bool` (initialized `false`):

```rust
struct ThreadCleanup {
    ctx: Arc<KernelContext>,
    state: Arc<ThreadHandleState>,
    skip_tls_detach: bool,
}

impl Drop for ThreadCleanup {
    fn drop(&mut self) {
        if !self.skip_tls_detach {
            self.ctx.modules.sync_active_guest_static_tls();
            // SAFETY: `notify_thread_tls` runs on thread exit with active KernelContext.
            unsafe { self.ctx.modules.notify_thread_tls(false) };
        }
        self.state.finished.store(true, Ordering::Release);
        self.state.done_event.set();
    }
}
```

Worker closure execution order:

1. `let _kernel_guard = KernelContext::enter(&ctx_child);`
2. `let _tls_guard = ctx_child.modules.enter_guest_static_tls().ok();`
3. `let mut _cleanup = ThreadCleanup { ctx: Arc::clone(&ctx_child), state: Arc::clone(&state_child), skip_tls_detach: false };`
4. If `start_gate` is `Some(gate)` (`CREATE_SUSPENDED`), `let _ = gate.wait();`.
5. If `catch_faults`, call `crate::exception_dispatch::ensure_thread_stack_guarantee();` (reserves 20 KiB on Windows x64 before any guest TLS callback or entry code runs; no-op on other targets and skipped for non-fault-catching workers).
6. `ctx_child.modules.sync_active_guest_static_tls();` (always runs on host TLS before entering `GuestTlsExecScope`).
7. Execute thread TLS attach + entry:
   - **`catch_faults == false` (unchanged):**
     - `unsafe { ctx_child.modules.notify_thread_tls(true) };`
     - `let entry: unsafe extern "win64" fn(usize) -> u32 = unsafe { std::mem::transmute(start_address) };`
     - `let code = run_guest_entry(|| u64::from(unsafe { entry(parameter) })) as u32;`
     - `state_child.exit_code.store(code, Ordering::Release);`
   - **`catch_faults == true` (opt-in recovery):**
     - Run `notify_thread_tls(true)` followed by `entry(parameter)` inside a single `run_guest_entry_catching_faults` call:
       - `GuestTlsExecScope` is reentrant: `run_tls_callbacks` saves `prev_in_guest = 1` and restores `1` on normal return; on fault, the outer `GuestTlsExecScope` in `run_guest_entry_catching_faults` drops and restores `in_guest = 0` and `host_tls_ptr`.
       - `ModuleManager::notify_thread_tls` drops its state mutex *before* invoking `run_tls_callbacks`, so no mutex is held during guest TLS callback execution.
       - A single `run_guest_entry_catching_faults` catches faults in both `DLL_THREAD_ATTACH` static TLS callbacks and the worker entry function without introducing an exit-code sentinel ambiguity for `ExitProcess` during attach.
       - Trade-off documented: a fault directly inside `notify_thread_tls(true)` skips dropping that function's local `Vec<Arc<LoadedImage>>` on the cold fatal-worker-fault path; when `notify_thread_tls(true)` returns normally before `entry(parameter)` runs, that `Vec` is already dropped.
     - Match `GuestEntryOutcome`:
       - `GuestEntryOutcome::Exited(code)`:
         - `state_child.exit_code.store(code as u32, Ordering::Release);`
         - `_cleanup.skip_tls_detach` remains `false` so normal `DLL_THREAD_DETACH` static TLS callbacks execute as before.
       - `GuestEntryOutcome::Faulted { exception_code, rip }`:
         - `_cleanup.skip_tls_detach = true;` (skip `DLL_THREAD_DETACH` static TLS callbacks after an unhandled fault, matching `boot_cli.rs`'s `unload_without_detach` policy so potentially corrupted guest TLS/lock state is never executed on detach).
         - `let tid = current_thread_id() as u32;`
         - `ctx_child.record_worker_fault(tid, exception_code, rip);`
         - `state_child.exit_code.store(exception_code, Ordering::Release);` (matches Win32 thread termination by unhandled exception and guarantees exit code is not `STILL_ACTIVE`).
         - Emit a capped trace record under `HleTraceCategory::Exception` when tracing is enabled.
8. `_cleanup` drops: runs `DLL_THREAD_DETACH` only when `!skip_tls_detach`, then **unconditionally** sets `finished = true` and `done_event.set()`.
9. `_tls_guard` and `_kernel_guard` drop normally.

### 2.5 Happens-before and invariant verification

- **Waiter visibility (no deadlock, no stale state):** `record_worker_fault` and `state_child.exit_code.store(exception_code, Ordering::Release)` both execute **before** `_cleanup::drop` calls `finished.store(true, Ordering::Release)` and `done_event.set()`. Any waiter woken by `WaitForSingleObject` / `WaitForMultipleObjects` is guaranteed to observe the final exit code (never `STILL_ACTIVE`) and the recorded `GuestFaultInfo`.
- **Main-thread isolation:** `GUEST_EXIT_ENV`, `GUEST_EXIT_CODE`, `GUEST_FAULT_RECOVERY_ARMED`, and `GUEST_FAULT_INFO` are all `thread_local!`. Each worker's `GuestJumpBuf` is stack-pinned on that worker's own stack. A faulting worker rewrites only its own `CONTEXT` via `try_recover_unhandled_guest_fault` and never reads or mutates any other thread's jump buffer or fault info.
- **Guest-UEF-first ordering & exclusions:** `dispatch_unhandled_exception_filter` is unchanged in its ordering and guard rails:
  - Guest VEH runs first (`host_vectored_exception_shim`).
  - OS frame-based SEH runs next via `.pdata`.
  - Guest UEF (shared via `KernelContext::unhandled_exception_filter`) runs before `try_recover_unhandled_guest_fault`; if it returns `EXCEPTION_CONTINUE_EXECUTION` (`-1`), recovery is not invoked and worker execution resumes.
  - Host RIPs chain `previous_filter` and never recover.
  - `EXCEPTION_STACK_OVERFLOW` returns `EXCEPTION_CONTINUE_SEARCH` and never recovers.
  - `EXCEPTION_NONCONTINUABLE` sets `can_recover = false` and never recovers.
- **Nested calls on a worker thread:**
  - `LoadLibrary` -> `DllMain` -> `run_guest_entry` saves/restores the worker's `GUEST_EXIT_ENV` and `GUEST_FAULT_RECOVERY_ARMED` cleanly.
  - Nested `run_guest_entry_catching_faults` saves/restores `prev_env`, `prev_armed`, and `prev_fault_info` cleanly.
- **Optional `ExitProcess` from a fault-catching worker:** `exit_process_impl` jumps to the worker's `GuestJumpBuf` with `GUEST_FAULT_INFO == None`, so `run_guest_entry_catching_faults` returns `GuestEntryOutcome::Exited(u64::from(code))`, records no fault, stores `code`, and runs normal cleanup and signaling.
- **No `exception_dispatch.rs` dispatch-logic changes needed:** The only change in `exception_dispatch.rs` is the `pub(crate) fn ensure_thread_stack_guarantee()` helper reusing the existing `kernel32` link block.

### 2.6 Note on `crates/nyxia-hle/src/lib.rs`

`lib.rs` does **not** strictly need modification because `pub mod kernel;` and `KernelContext` are already public at crate root (callers can write `nyxia_hle::kernel::GuestFaultInfo` and call `ctx.first_worker_fault()`, `ctx.worker_fault_count()`, `ctx.set_worker_fault_recovery(...)`, and `ctx.worker_fault_recovery()`).

**Optional convenience flag:** `lib.rs` currently re-exports `GuestEntryOutcome` alongside `KernelContext` (`crates/nyxia-hle/src/lib.rs:59-64`). Adding `GuestFaultInfo` to that re-export list is a 1-token consistency improvement if the coordinator wants to allow `nyxia_hle::GuestFaultInfo`.

---

## 3. Test Plan (`crates/nyxia-hle/tests/guest_fault_recovery_tests.rs`)

Keep the existing `unload_without_detach_skips_dll_main_process_detach` test untouched. All new tests stay under the existing `#![cfg(all(windows, target_arch = "x86_64"))]` gate.

### Shared test scaffolding

- Serialize the new tests with a file-local `static WORKER_FAULT_TEST_LOCK: Mutex<()> = Mutex::new(());` (recovering from poison) because `HostExceptionDispatchGuard`, `SetUnhandledExceptionFilter`, and module span registration are process-global.
- Use a distinct non-overlapping `image_base` for each synthetic PE (none colliding with `0x0000_0002_1000_0000`, `0x0000_0002_1010_0000`, or `0x0000_0002_1020_0000` used by existing tests):
  - Test 1 (`INT 3`): `0x0000_0002_1030_0000`
  - Test 2 (`AV`): `0x0000_0002_1040_0000`
  - Test 3 (UEF handles `INT 3`): `0x0000_0002_1050_0000`
  - Test 4 (normal clean return): `0x0000_0002_1060_0000`
  - Optional Test 5 (UEF returns `EXCEPTION_CONTINUE_SEARCH` -> recovers): `0x0000_0002_1070_0000`
- Reuse `build_minimal_pe64` with a `.text` section layout:
  - `RVA 0x1000`: minimal `DllMain` returning `1` (`B8 01 00 00 00 C3`).
  - `RVA 0x1040`: worker thread entry stub (`start_address = base + 0x1040`), padded cleanly at offset `0x40` inside the `0x200`-byte `.text` buffer.
- Note: `build_minimal_pe64` has no `IMAGE_TLS_DIRECTORY64`, so `load_module` runs `DllMain(DLL_PROCESS_ATTACH)` only (not `run_tls_callbacks`).
- In each test:
  - Install `let _dispatch_guard = HostExceptionDispatchGuard::install();`.
  - Create a fresh `TempDir` and `KernelContext`, enter `KernelContext::enter(&ctx)`, and enter `ctx.modules().enter_guest_static_tls().unwrap()`.
  - Snapshot `host_tls_before = read_gs_tls_pointer()` and `frame_ptr = current_thread_swap_frame()`.
  - Run the thread spawn, wait, and exit-code checks inside `nyxia_hle::run_guest_entry_catching_faults(|| { ... 42 })`.
  - Assert the main thread returns `GuestEntryOutcome::Exited(42)` (proving the worker fault never corrupted the main thread's `GuestJumpBuf` or `GUEST_FAULT_INFO`), `read_gs_tls_pointer() == host_tls_before`, and `(*frame_ptr).in_guest == 0`.
  - Call `ctx.unload_without_detach()` after faulted tests and `ctx.unload_modules()` after clean tests.

### Test cases

1. **`worker_thread_int3_recovers_signals_and_records_fault`**
   - Worker stub at `RVA 0x1040`: `[0xCC, 0xB8, 0x99, 0x00, 0x00, 0x00, 0xC3]` (`int3; mov eax, 0x99; ret`).
   - Spawn via `ctx.create_thread(0, base + 0x1040, 0, 0)` inside `run_guest_entry_catching_faults`.
   - `ctx.wait_for_single_object(h_thread, 5_000)` == `WAIT_OBJECT_0` (proves no deadlock and host survived).
   - `ctx.get_exit_code_thread(h_thread).unwrap()` == `EXCEPTION_BREAKPOINT` (not `STILL_ACTIVE`, not `0x99`).
   - `ctx.worker_fault_count()` == `1`.
   - `ctx.first_worker_fault()` == `Some(GuestFaultInfo { thread_id: tid, exception_code: EXCEPTION_BREAKPOINT, rip: base + 0x1040 })`.
   - Main thread outcome == `GuestEntryOutcome::Exited(42)`.

2. **`worker_thread_access_violation_recovers_signals_and_records_fault`**
   - Worker stub at `RVA 0x1040`: `[0x31, 0xC0, 0x8B, 0x00, 0xC3]` (`xor eax, eax; mov eax, [rax]; ret`).
   - Spawn via `ctx.create_thread(0, base + 0x1040, 0, 0)` inside `run_guest_entry_catching_faults`.
   - `ctx.wait_for_single_object(h_thread, 5_000)` == `WAIT_OBJECT_0`.
   - `ctx.get_exit_code_thread(h_thread).unwrap()` == `EXCEPTION_ACCESS_VIOLATION`.
   - `ctx.worker_fault_count()` == `1`.
   - `ctx.first_worker_fault()` == `Some(GuestFaultInfo { thread_id: tid, exception_code: EXCEPTION_ACCESS_VIOLATION, rip: base + 0x1042 })`.
   - Main thread outcome == `GuestEntryOutcome::Exited(42)`.

3. **`worker_thread_guest_uef_continue_execution_runs_first_without_recovery`**
   - Worker stub at `RVA 0x1040`: `[0xCC, 0xB8, 0xFE, 0xCA, 0x00, 0x00, 0xC3]` (`int3; mov eax, 0xCAFE; ret`).
   - Register a test `extern "win64" fn(ptrs: *mut ExceptionPointers) -> i32` via `nyxia_hle::kernel::abi::win64_set_unhandled_exception_filter`:
     - Increments an `AtomicU32` counter.
     - Asserts `(*(*ptrs).exception_record).exception_code == EXCEPTION_BREAKPOINT`.
     - Advances `(*((*ptrs).context_record.cast::<Win64ContextPrefix>())).rip += 1` (skips the 1-byte `0xCC`).
     - Returns `EXCEPTION_CONTINUE_EXECUTION` (`-1`).
   - Spawn worker inside `run_guest_entry_catching_faults`.
   - Reset `win64_set_unhandled_exception_filter(0)` before dropping context / returning (also via a tiny cleanup guard so assertion panics do not leak state).
   - Assertions:
     - UEF call counter == `1`.
     - `ctx.wait_for_single_object(h_thread, 5_000)` == `WAIT_OBJECT_0`.
     - `ctx.get_exit_code_thread(h_thread).unwrap()` == `0xCAFE` (proves execution resumed past `INT 3`!).
     - `ctx.worker_fault_count()` == `0`.
     - `ctx.first_worker_fault()` == `None`.
     - Main thread outcome == `GuestEntryOutcome::Exited(42)`.

4. **`worker_thread_normal_return_preserves_exit_code_with_fault_catching_active`**
   - Worker stub at `RVA 0x1040`: `[0x89, 0xC8, 0xC3]` (`mov eax, ecx; ret`, echoing the `parameter`).
   - Spawn via `ctx.create_thread(0, base + 0x1040, 0x1234, 0)` inside `run_guest_entry_catching_faults`.
   - `ctx.wait_for_single_object(h_thread, 5_000)` == `WAIT_OBJECT_0`.
   - `ctx.get_exit_code_thread(h_thread).unwrap()` == `0x1234`.
   - `ctx.worker_fault_count()` == `0`.
   - `ctx.first_worker_fault()` == `None`.
   - Main thread outcome == `GuestEntryOutcome::Exited(42)`.

5. **Recommended bonus test (`worker_thread_guest_uef_continue_search_falls_through_to_recovery`)**
   - Same `INT 3` stub at `RVA 0x1040`, guest UEF increments counter and returns `EXCEPTION_CONTINUE_SEARCH` (`0`).
   - Assert UEF counter == `1`, `WAIT_OBJECT_0`, `exit_code == EXCEPTION_BREAKPOINT`, `worker_fault_count() == 1`, `first_worker_fault()` matches `tid`/`EXCEPTION_BREAKPOINT`/`base + 0x1040`, main thread outcome == `GuestEntryOutcome::Exited(42)`.

---

## 4. Verification Commands (for Author)

Run under the repo's CPU lock (Windows x86-64):

- `cargo fmt --all -- --check`
- `cargo test -p nyxia-hle --locked --test guest_fault_recovery_tests`
- `cargo test -p nyxia-hle --locked --lib exception_dispatch`
- `cargo test -p nyxia-hle --locked --lib fault_recovery_isolation_tests`
- `python tools/privacy_scan.py .`
