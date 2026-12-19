# Plan: Wire Context Worker Fault Recovery in Boot Paths and Threadpool Callbacks

## Scope and Ownership

Issue #218 wires existing context-level worker fault recovery (`KernelContext::set_worker_fault_recovery`) into the live boot and session entry paths and extends opt-in fault catching to Win32 threadpool callbacks.

### Exclusive Author Files
- `crates/nyxia-hle/src/threadpool.rs`
- `crates/nyxia-hle/tests/guest_fault_recovery_tests.rs`
- `crates/nyxia-app/src/boot_cli.rs`
- `crates/nyxia-app/src/runtime.rs`

### Untouched Files (Owned Elsewhere)
- Do **not** edit `dxil.rs`, `device.rs`, `trace.rs`, or `boot_summary.rs`.
- Do **not** change `BootProbeSummary` / `BootFaultSummary` JSON schema.
- Do **not** edit `crates/nyxia-hle/src/gdk.rs`.

### Prerequisite `pub(crate)` Tweaks Flagged in `crates/nyxia-hle/src/kernel.rs`

`crates/nyxia-hle/src/kernel.rs` is currently read-only in this slice. Because `threadpool.rs` cannot call private methods on `KernelContext`, the coordinator should approve this minimal `pub(crate)` adjustment before the Author implements Section 2:

1. **Required:** Change `KernelContext::record_worker_fault` (line 1209) from `fn` to `pub(crate) fn`.
2. **Recommended (for `create_thread` parity):** Add `pub(crate) fn should_catch_worker_faults(&self) -> bool` returning `self.worker_fault_recovery.load(Ordering::Acquire) || GUEST_FAULT_RECOVERY_ARMED.try_with(|c| c.get()).unwrap_or(false)`. Both `create_thread` (line 2349) and `threadpool.rs` reuse it so workers spawned either under `set_worker_fault_recovery(true)` or directly inside `run_guest_entry_catching_faults` behave identically.
3. **Recommended (for `DLL_THREAD_ATTACH`/`DLL_THREAD_DETACH` safety parity with `create_thread`):** On `TlsExitNotifier` / `WorkerContextGuard` (lines 432–462), add a `notify_detach: bool` flag (default `true`), `pub(crate) fn enter_without_tls_notify(ctx: &Arc<KernelContext>) -> Self` (enters `KernelContext` + `GuestStaticTlsGuard` + `sync_active_guest_static_tls` without invoking `notify_thread_tls(true)`), and `pub(crate) fn skip_tls_detach(&mut self)` (sets `notify_detach = false`). Existing `WorkerContextGuard::enter` stays unchanged so `gdk.rs` needs no edits.
   - *Fallback if keeping `kernel.rs` strictly to (1):* `threadpool.rs` uses `WorkerContextGuard::enter` unchanged and wraps only the callback inside `run_guest_entry_catching_faults`. Tradeoff: `DLL_THREAD_ATTACH` runs outside the fault landing pad and `DLL_THREAD_DETACH` still runs after a recovered callback fault.
4. **Optional (strictly non-blocking timeout teardown):** Add `pub fn try_first_worker_fault(&self) -> Option<GuestFaultInfo>` using `self.first_worker_fault.try_lock().ok().and_then(|g| *g)`. (The zero-fault path already avoids locking by checking `worker_fault_count() > 0` first.)

Note: `ensure_thread_stack_guarantee()` in `crates/nyxia-hle/src/exception_dispatch.rs` (line 946) is already `pub(crate)`. `KernelContext::set_worker_fault_recovery`, `worker_fault_recovery`, `first_worker_fault`, `worker_fault_count`, `run_guest_entry_catching_faults`, and `GuestEntryOutcome` are already `pub`.

---

## 1. Boot Paths: `boot_cli.rs` and `runtime.rs`

All three production sites that install `HostExceptionDispatchGuard` are the exact sites that should enable `set_worker_fault_recovery(true)`. Enabling it **immediately after** `HostExceptionDispatchGuard::install()` (and **before** `load_module(...)`) ensures:
- Recovery is never armed without an active host exception dispatcher.
- Workers spawned during `DllMain(DLL_PROCESS_ATTACH)` (nested `run_guest_entry`, where TLS `GUEST_FAULT_RECOVERY_ARMED` is cleared) and during dynamic `LoadLibrary` are both protected.
- `BootStage::Map` is untouched because no guest code executes there.

### 1.1 `crates/nyxia-app/src/boot_cli.rs`

#### Helper for privacy-safe formatting
Add a small local helper (reusing `fault_exception_name` and `lookup_module_base_for_pc`):
```rust
fn format_worker_fault_line(count: u64, fault: nyxia_hle::kernel::GuestFaultInfo) -> String {
    let name = fault_exception_name(fault.exception_code);
    match lookup_module_base_for_pc(fault.rip).map(|base| fault.rip.saturating_sub(base)) {
        Some(rva) => format!(
            "Worker Faults Recovered: count={count} first_tid={} exception=0x{:08X} [{name}] rva=0x{rva:X}",
            fault.thread_id, fault.exception_code
        ),
        None => format!(
            "Worker Faults Recovered: count={count} first_tid={} exception=0x{:08X} [{name}]",
            fault.thread_id, fault.exception_code
        ),
    }
}
```
Never print raw `fault.rip`; only emit module-relative `rva` when `lookup_module_base_for_pc` resolves it.

#### Exact `set_worker_fault_recovery(true)` call sites
1. **`BootStage::Init` (immediately after `_guest_exception_dispatch = HostExceptionDispatchGuard::install()`):**
   ```rust
   #[cfg(all(windows, target_arch = "x86_64"))]
   let _guest_exception_dispatch = HostExceptionDispatchGuard::install();
   #[cfg(all(windows, target_arch = "x86_64"))]
   ctx.set_worker_fault_recovery(true);
   ```
2. **`BootStage::Entry` (immediately after `_guest_exception_dispatch = HostExceptionDispatchGuard::install()`, before spawning `nyxia-guest-entry`):**
   ```rust
   #[cfg(all(windows, target_arch = "x86_64"))]
   let _guest_exception_dispatch = HostExceptionDispatchGuard::install();
   #[cfg(all(windows, target_arch = "x86_64"))]
   ctx.set_worker_fault_recovery(true);
   ```

#### Checking `first_worker_fault()` on every exit path
When `worker_fault_count() == 0`, stdout output remains **byte-for-byte unchanged** so all existing `INIT_OK`, `EXITED`, `FAULTED`, and `TIMEOUT` assertions pass unaffected.

| Path | Action when `ctx.worker_fault_count() > 0` and `first_worker_fault()` is `Some(wf)` |
| --- | --- |
| `BootStage::Init` (after `ctx.load_module` returns `Ok`) | Append `format_worker_fault_line(count, wf)`, `append_thread_summary`, and `append_recent_hle_calls`. **Do not** call `ctx.unload_modules()` (skip `DLL_PROCESS_DETACH` on potentially corrupted guest state). Reuse the `has_live_threads` check: call `ctx.unload_without_detach()` if no live threads, otherwise `session_host_guard.shutdown_now(false)`, forget `_d3d_guard`, drop `_kernel_guard`, forget `ctx`, and finalize `dump_guard`. Recommended: preserve `BootProbeStatus::InitOk` (line `Status: INIT_OK (worker fault recovered)`) since `load_module` completed and worker faults were recovered. *(Design decision flagged below if owner prefers escalating to `Faulted`.)* |
| `BootStage::Entry` -> `EntryWorkerOutcome::Exited` | **Before** calling `worker_ctx.unload_modules()` inside the worker closure, check `worker_ctx.worker_fault_count() > 0`. If zero, call `worker_ctx.unload_modules()` as today. If non-zero, compute `thread_summary` / `has_live_threads` and skip `DLL_PROCESS_DETACH` (`worker_ctx.unload_without_detach()` when `!has_live_threads`, otherwise skip unload). Carry `worker_fault_summary: Option<(u64, GuestFaultInfo)>` + optional `thread_summary` (or re-read `ctx` on the parent thread right after `handle.join()`). In the parent arm, append `format_worker_fault_line(count, wf)` and (if `has_live_threads`) perform the non-blocking leak teardown instead of quiescing. Keep `status = BootProbeStatus::Exited` and `exit_code = Some(code)` *(see decision note below)*. |
| `BootStage::Entry` -> `EntryWorkerOutcome::Faulted` | Keep `status = BootProbeStatus::Faulted` and `fault_exception_code = Some(exception_code)` as the primary fault. After `handle.join()` (and before forgetting `ctx`), if `ctx.worker_fault_count() > 0` and `let Some(wf) = ctx.first_worker_fault()`, append `format_worker_fault_line(count, wf)`. |
| `BootStage::Entry` -> `RecvTimeoutError::Timeout` | Keep `status = BootProbeStatus::Timeout`. Before `std::mem::forget(ctx)`, check lock-free `let count = ctx.worker_fault_count();`. Only if `count > 0`, read `ctx.try_first_worker_fault()` (or `ctx.first_worker_fault()` if helper #4 is skipped) and append `format_worker_fault_line(count, wf)`. This preserves the non-blocking timeout teardown invariant (`LAST_TIMEOUT_PHASE_MS`). |
| `BootStage::Entry` -> `RecvTimeoutError::Disconnected` | Keep the existing `bail!`, optionally appending `format_worker_fault_line` to the error message if `ctx.worker_fault_count() > 0`. |

*(Design decision for owner/coordinator: on `Init` and `Entry::Exited`, this plan recommends **preserving the primary status** (`InitOk` / `Exited`) while emitting `Worker Faults Recovered:` and skipping `DLL_PROCESS_DETACH`, because the main entry returned cleanly and worker faults were recovered. If CI probes should instead fail hard whenever any worker fault occurred, flip `status = BootProbeStatus::Faulted` and `fault_exception_code = Some(wf.exception_code)` in those two arms; no `boot_summary.rs` schema change is needed either way.)*

### 1.2 `crates/nyxia-app/src/runtime.rs`

#### Exact `set_worker_fault_recovery(true)` call site
In `run_session_inner`, immediately after `guest_exception_dispatch` is installed and before `kernel.load_module(&exe_vfs_path, Some(load_opts))`:
```rust
#[cfg(all(windows, target_arch = "x86_64"))]
let guest_exception_dispatch = nyxia_hle::HostExceptionDispatchGuard::install();
#[cfg(all(windows, target_arch = "x86_64"))]
kernel.set_worker_fault_recovery(true);
```

#### Checking `first_worker_fault()` on exit paths
- **`Ok(GuestEntryOutcome::Exited(code))`:**
  - Before calling `kernel.unload_modules()`, check `let count = kernel.worker_fault_count();`.
  - If `count == 0`: keep existing behavior unchanged (`unsafe { kernel.unload_modules() }`, log exit code, return `Ok(())`).
  - If `count > 0` and `let Some(wf) = kernel.first_worker_fault()`:
    - `push_log` the same privacy-safe message format (using `fault_exception_name` and `lookup_module_base_for_pc` for module-relative `rva`, never raw `rip`).
    - Inspect `kernel.handles().try_thread_summary()` and reuse the exact same `has_live_threads` teardown block as `Ok(GuestEntryOutcome::Faulted)` (`kernel.unload_without_detach()` if `!has_live_threads`; otherwise revoke `session_host_guard.shutdown_now(false)` and leak guards/`loaded`/`d3d_ctx`/`kernel` so no live worker hits unmapped code).
    - Log `Guest returned exit code {code}` and return `Ok(())` (avoiding flipping `RuntimeState` to `Failed` when the primary entry exited cleanly and the worker fault was recovered).
- **`Ok(GuestEntryOutcome::Faulted { exception_code, rip })`:**
  - Keep existing primary fault logging and teardown.
  - Before unloading/forgetting `kernel`, if `kernel.worker_fault_count() > 0` and `let Some(wf) = kernel.first_worker_fault()`, `push_log` the recovered worker fault summary line as well.

*(Optional tidy-up inside `runtime.rs`: extract the `has_live_threads` teardown sequence shared between `Faulted` and `Exited`-with-worker-fault so the `std::mem::forget` ordering is maintained in one place.)*

---

## 2. Opt-In Fault Catching in `crates/nyxia-hle/src/threadpool.rs`

There are **four** callback spawn sites in `threadpool.rs`:
1. `win64_submit_threadpool_work` (`WorkState`, tracks `in_flight` + `cv`)
2. `win64_set_threadpool_timer` (`TimerState`, tracks `in_flight` + `cv` per callback invocation inside periodic loop)
3. `win64_set_threadpool_wait` (`WaitState`, tracks `in_flight` + `cv`)
4. `win64_queue_user_work_item` (fire-and-forget `LPTHREAD_START_ROUTINE`, no `in_flight` / `cv`)

### 2.1 RAII `InFlightGuard` (Always Decrement + Notify)

Add a private RAII guard in `threadpool.rs`:
```rust
struct InFlightGuard<'a> {
    in_flight: &'a Mutex<usize>,
    cv: &'a Condvar,
}

impl Drop for InFlightGuard<'_> {
    fn drop(&mut self) {
        let mut count = self.in_flight.lock().unwrap_or_else(|e| e.into_inner());
        *count = count.saturating_sub(1);
        self.cv.notify_all();
    }
}
```

Placement and drop order:
- **`win64_submit_threadpool_work`:** Construct `let _in_flight = InFlightGuard { in_flight: &state.in_flight, cv: &state.cv };` at the **top** of the spawned closure, before the cancellation check and before `WorkerContextGuard`. Because Rust drops locals in reverse declaration order, `_worker_ctx` always drops *before* `_in_flight` decrements and calls `cv.notify_all()`.
- **`win64_set_threadpool_wait`:** Construct `let _in_flight = ...` at the **top** of the spawned closure, covering the wait slice loop, cancellation check, `WorkerContextGuard`, and callback invocation. Same guaranteed drop order.
- **`win64_set_threadpool_timer`:** Construct `let _in_flight = ...` immediately after incrementing `*count += 1` inside the callback loop (and explicitly `drop(_in_flight)` before sleeping between periodic ticks so `WaitForThreadpoolTimerCallbacks` never blocks during idle timer sleep). On fault (or on `ms_period == 0` completion), drop `worker_ctx.take()` **before** `_in_flight` drops so callers waking from `WaitForThreadpoolTimerCallbacks` never observe an active `KernelContext` / guest TLS guard.

### 2.2 Capture `catch_faults` on the Spawning Thread

At **all four** spawn sites, capture `catch_faults` before `std::thread::spawn` (required because `GUEST_FAULT_RECOVERY_ARMED` is thread-local on the spawning thread):
```rust
let parent_ctx = KernelContext::current();
let catch_faults = parent_ctx
    .as_ref()
    .is_some_and(KernelContext::should_catch_worker_faults);
```
*(If `kernel.rs` keeps only `record_worker_fault` as `pub(crate)`, replace `should_catch_worker_faults` with `worker_fault_recovery`.)*

### 2.3 Shared Fault-Catching Callback Helper

Add one private helper in `threadpool.rs` reused by all four sites:
```rust
fn invoke_tp_callback(
    parent_ctx: Option<&Arc<KernelContext>>,
    worker_ctx: Option<&mut WorkerContextGuard>, // used under Option B
    catch_faults: bool,
    notify_tls_attach: bool,
    label: &'static str,
    invoke: impl FnOnce(),
) -> bool {
    if catch_faults {
        crate::exception_dispatch::ensure_thread_stack_guarantee();
        let outcome = run_guest_entry_catching_faults(|| {
            if notify_tls_attach {
                if let Some(ctx) = parent_ctx {
                    // SAFETY: Called after entering KernelContext and static TLS.
                    unsafe { ctx.modules().notify_thread_tls(true) };
                }
            }
            invoke();
            0
        });
        match outcome {
            GuestEntryOutcome::Exited(_) => false,
            GuestEntryOutcome::Faulted {
                exception_code,
                rip,
            } => {
                if let Some(guard) = worker_ctx {
                    guard.skip_tls_detach();
                }
                if let Some(ctx) = parent_ctx {
                    let tid = nyxia_os::current_thread_id() as u32;
                    ctx.record_worker_fault(tid, exception_code, rip);
                }
                if crate::trace::should_trace_capped(crate::trace::HleTraceCategory::Exception) {
                    let rva = crate::seh::lookup_module_base_for_pc(rip)
                        .map(|base| rip.saturating_sub(base));
                    match rva {
                        Some(rva) => crate::trace::record_hle_call(format!(
                            "{label} fault recovered (code={exception_code:#x}, rva={rva:#x})"
                        )),
                        None => crate::trace::record_hle_call(format!(
                            "{label} fault recovered (code={exception_code:#x})"
                        )),
                    }
                }
                true
            }
        }
    } else {
        let _exec_scope = crate::tls_bridge::GuestTlsExecScope::enter();
        invoke();
        false
    }
}
```

Key details per callback site:
- **`run_guest_entry_catching_faults` already enters `GuestTlsExecScope::enter()`** internally, so the `catch_faults` branch does not need a redundant outer `GuestTlsExecScope::enter()`.
- **Entering `WorkerContextGuard`:** When `catch_faults` is `true` (under Option B), use `WorkerContextGuard::enter_without_tls_notify` and pass `notify_tls_attach = true` once per thread:
  - Work, Wait, QueueUserWorkItem: always `notify_tls_attach = true`.
  - Timer: keep `let mut tls_attached = false;` outside the loop; pass `!tls_attached` and set `tls_attached = true` on the first iteration (avoids repeating `DLL_THREAD_ATTACH` on periodic ticks). If `invoke_tp_callback` returns `true` (faulted), `drop(worker_ctx.take()); break;` immediately exits the loop so a faulting periodic timer (`ms_period > 0`) never spin-faults.
- **Imports to add in `threadpool.rs`:** `GuestEntryOutcome`, `run_guest_entry_catching_faults` from `crate::kernel` (and `nyxia_os::current_thread_id` + `crate::exception_dispatch::ensure_thread_stack_guarantee` called directly).

---

## 3. Synthetic Win64 Tests in `crates/nyxia-hle/tests/guest_fault_recovery_tests.rs`

All new tests stay inside the existing `#![cfg(all(windows, target_arch = "x86_64"))]` file, acquire `worker_fault_lock()`, install `HostExceptionDispatchGuard::install()`, reuse `build_minimal_pe64` + `build_worker_text` with unique non-overlapping preferred image bases continuing the file's existing sequence, and verify host `gs:[0x58]` TLS restoration (`read_gs_tls_pointer()`).

Helper recommendation for threadpool wait calls: run `win64_wait_for_threadpool_*_callbacks` on a helper thread sending `()` over an `mpsc::channel`, and assert `recv_timeout(Duration::from_secs(5)).is_ok()` so an `in_flight` regression fails fast instead of hanging CI.

### Test 1: `context_worker_fault_recovery_protects_nested_run_guest_entry_spawn`
Simulates `DllMain` running inside `LoadLibrary` (nested `run_guest_entry`, which clears TLS `GUEST_FAULT_RECOVERY_ARMED`) spawning a background worker via `ctx.create_thread(...)`:
- Load minimal DLL whose worker stub executes `INT 3` followed by a sentinel return.
- Assert `!ctx.worker_fault_recovery()` by default (do **not** spawn an unprotected crashing thread in-process).
- Call `ctx.set_worker_fault_recovery(true)` and assert `ctx.worker_fault_recovery()`.
- Execute outer `run_guest_entry_catching_faults` -> inner `nyxia_hle::kernel::run_guest_entry` -> `ctx.create_thread(0, entry_va, 0, 0)` -> `ctx.wait_for_single_object(h_thread, 5_000)` -> `ctx.get_exit_code_thread(h_thread)`.
- Assert:
  - Outer outcome is `GuestEntryOutcome::Exited(expected_sentinel)`.
  - Host `gs:[0x58]` unchanged.
  - `wait_res == WAIT_OBJECT_0` and `exit_code == EXCEPTION_BREAKPOINT`.
  - `ctx.worker_fault_count() == 1`.
  - `ctx.first_worker_fault() == Some(GuestFaultInfo { thread_id: tid, exception_code: EXCEPTION_BREAKPOINT, rip: entry_va })`.
- Teardown with `ctx.unload_without_detach()`, assert `loaded_count() == 0` and `lookup_module_base_for_pc` returns `None`.

### Test 2: `threadpool_work_callback_int3_recovers_drains_in_flight_and_records_fault`
Verifies `SubmitThreadpoolWork` recovers under context-level recovery even when submitted from a nested `run_guest_entry` frame:
- Load minimal DLL with an `INT 3` worker stub.
- Call `ctx.set_worker_fault_recovery(true)`.
- Inside `nyxia_hle::kernel::run_guest_entry`, create work with `win64_create_threadpool_work(entry_va, 0, ptr::null())` and submit with `win64_submit_threadpool_work(work)`.
- Wait with `win64_wait_for_threadpool_work_callbacks(work, 0)` via the 5 s channel-timeout helper (proves `in_flight` decremented to `0` and `cv.notify_all()` fired).
- Close with `win64_close_threadpool_work(work)`.
- Assert:
  - Wait finished within 5 s.
  - Host `gs:[0x58]` unchanged.
  - `ctx.worker_fault_count() == 1`.
  - `ctx.first_worker_fault()` has `thread_id != 0`, `exception_code == EXCEPTION_BREAKPOINT`, `rip == entry_va`.
- Teardown with `ctx.unload_without_detach()`, assert module unloaded.

### Test 3: `threadpool_timer_callback_int3_recovers_stops_periodic_timer_and_records_fault`
Verifies `SetThreadpoolTimer` recovers on fault, breaks out of the periodic loop, and drains `in_flight`:
- Load minimal DLL with an `INT 3` callback stub.
- Call `ctx.set_worker_fault_recovery(true)`.
- Create timer via `win64_create_threadpool_timer(entry_va, 0, ptr::null())`.
- Arm immediate periodic timer via `win64_set_threadpool_timer(timer, &due_relative_immediate, 10, 0)` (negative relative FILETIME due time, non-zero period).
- Poll `ctx.worker_fault_count() >= 1` up to 5 s (ensures timer actually fired before cancellation).
- Sleep briefly (50 ms, > several timer periods) and confirm `ctx.worker_fault_count()` stays at `1` (periodic loop stopped after fault).
- Wait via `win64_wait_for_threadpool_timer_callbacks(timer, 1)` under the 5 s timeout helper, then `win64_close_threadpool_timer(timer)`.
- Assert `ctx.worker_fault_count() == 1`, `first_worker_fault()` has `exception_code == EXCEPTION_BREAKPOINT` and `rip == entry_va`, host TLS unchanged, and clean `ctx.unload_without_detach()`.

### Test 4: `threadpool_wait_callback_int3_recovers_drains_in_flight_and_records_fault`
Verifies `SetThreadpoolWait` recovers on fault and drains `in_flight`:
- Load minimal DLL with an `INT 3` callback stub.
- Call `ctx.set_worker_fault_recovery(true)`.
- Create an already-signaled manual-reset event via `ctx.create_event(true, true)`.
- Create wait object via `win64_create_threadpool_wait(entry_va, 0, ptr::null())` and arm via `win64_set_threadpool_wait(wait, h_event, ptr::null())`.
- Wait via `win64_wait_for_threadpool_wait_callbacks(wait, 0)` under the 5 s timeout helper, then `win64_close_threadpool_wait(wait)` and `ctx.close_handle(h_event)`.
- Assert wait finished within 5 s, `ctx.worker_fault_count() == 1`, `first_worker_fault()` has `exception_code == EXCEPTION_BREAKPOINT` and `rip == entry_va`, host TLS unchanged, and clean `ctx.unload_without_detach()`.

---

## Verification Checklist (For Author After Approval)
- Run targeted Win64 fault-recovery tests in `nyxia-hle`.
- Run `nyxia-app` unit tests covering `boot_cli` and `runtime` (ensuring existing `INIT_OK`, `EXITED`, `FAULTED`, and `TIMEOUT` report assertions remain unchanged when `worker_fault_count() == 0`).
- Verify `cargo` builds cleanly on non-Windows/non-x86_64 cfg guards (no unused import/variable warnings around `#[cfg(all(windows, target_arch = "x86_64"))]`).
