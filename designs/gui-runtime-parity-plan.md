# GUI `LaunchSession` Runtime Parity Plan (Issue #208)

## Goal

Bring the GUI title launcher in `crates/nyxia-app/src/runtime.rs` (`LaunchSession`, `spawn_session`, `stop`, `run_session_thread`, `run_session_inner`, `resolve_guest_executable`, `inspect_unresolved_imports`) to full hardening parity with the `--boot-probe` runtime in `crates/nyxia-app/src/boot_cli.rs`, without changing `--boot-probe` behavior or touching `crates/nyxia-d3d12/`.

## Scope & Files

- **Primary edits:** `crates/nyxia-app/src/runtime.rs`
- **Minimal visibility-only edits:** `crates/nyxia-app/src/boot_cli.rs`
  - Change visibility from private to `pub(crate)` on pure helpers already tested there (no behavioral change):
    - `collect_vfs_files_sorted`
    - `resolve_entry_executable`
    - `parent_dir`
    - `collect_search_dirs`
    - `fault_exception_name` (also ensure a non-`x86_64` fallback arm returns `"UNKNOWN_EXCEPTION"` so `runtime.rs` builds cleanly on all targets)
  - Reuse `boot_cli::build_full_hle_registry()` (already `pub(crate)`).
- **Untouched:** `crates/nyxia-d3d12/` (owned by a parallel track), `crates/nyxia-hle/`, and all `--boot-probe` execution paths.
- **Note on sibling launchers:** `LaunchSession::start_homebrew_3d_demo` and `LaunchSession::start_bench` only need the new struct field initialized to `Arc::new(Mutex::new(None))`; migrating their threads to `SessionHostGpu` is out of scope for this issue.

---

## Parity Gap Summary

| Area | Current `runtime.rs` | Hardened `boot_cli.rs` | Target `runtime.rs` |
| --- | --- | --- | --- |
| GPU teardown | Raw `Arc<dyn HostGpu>` (`VkHost`); no revoke on `stop()`, no `wait_idle()` on exit | `Arc<SessionHostGpu>` + `SessionHostShutdownGuard` (`shutdown_quiesce(true)` on clean exit / fault without live threads; `false` on timeout / fault with live threads) | `Arc<SessionHostGpu>` stored in `LaunchSession` + `SessionHostShutdownGuard` in `run_session_inner` |
| Thread stack | Default OS thread stack, no stack guarantee | `.stack_size(8 * 1024 * 1024)` + Windows x86-64 `SetThreadStackGuarantee` (20 KiB) | Same stack size + `SetThreadStackGuarantee` on Windows x86-64 |
| Exception dispatch | None | `HostExceptionDispatchGuard::install()` on Windows x86-64 | Same guard on Windows x86-64 |
| COM TLS wrapper | Not installed | `nyxia_d3d12::set_com_vtable_slot_wrapper(nyxia_hle::tls_bridge::wrap_host_thunk)` | Call before creating/entering `D3D12RuntimeContext` (idempotent `OnceLock`) |
| Entry resolution | Root-only `MicrosoftGame.config` and `read_dir("")`; no XML comment stripping, no `vfs.stat` check, no `add_search_dir` | Recursive VFS scan, shallowest `MicrosoftGame.config`, comment stripping, relative path resolution, `vfs.stat` check, `add_search_dir(entry_dir)` | Reuse `boot_cli` helpers + `kernel.modules().add_search_dir(entry_dir)` |
| Import pre-check | Direct imports of entry EXE only; skips any DLL whose raw filename exists via `vfs.stat` | `dry_run_load_plan_from_vfs` (full eager + delay closure, export verification, search dirs) | Use `dry_run_load_plan_from_vfs`; gate `RuntimeState::Diagnostics` on `!plan.is_ready()` (eager missing only) |
| Static TLS | Not entered before `load_module` | `enter_guest_static_tls()` before `load_module(..., Some(LoadOptions { resolve_delay_imports: true, .. }))` | Same sequence |
| Entry call & fault recovery | `call_entry_u64(0)`; no `unload_modules()` on exit, no fault recovery | `call_entry_u64_catching_faults(entry_base)`; `Exited` -> `unload_modules()`, `Faulted` -> RVA + thread summary + `unload_without_detach()` if no live threads (else leak safely) | Same contract; `Faulted` logs sanitized diagnostic and returns `Err` so UI transitions to `RuntimeState::Failed` |
| Unit testability | Hardcoded `GantryContext` / `VkHost` | `injected_host` test seam | Generic `init_host` closure + `#[cfg(test)] run_session_with_host(...)` |

---

## Detailed Design

### 1. Deterministic Vulkan Teardown (`SessionHostGpu` + `SessionHostShutdownGuard`)

#### `LaunchSession` field
Add to `LaunchSession`:
```rust
session_host: Arc<Mutex<Option<Arc<SessionHostGpu>>>>,
```
Initialize to `Arc::new(Mutex::new(None))` in `start_homebrew_3d_demo`, `start_bench`, and `spawn_session`.

#### `LaunchSession::stop()`
Preserve non-blocking UI behavior while revoking the GPU host immediately:
1. Call `self.frame_sink.request_stop()`.
2. Mute and request stop on `self.audio_stream` (unchanged).
3. Take `let session_host = self.session_host.lock().unwrap_or_else(|p| p.into_inner()).take();`
   - If `Some(host)`, call `host.shutdown_quiesce(false)`.
   - This atomically sets `revoked = true`, takes `inner` out of `SessionHostGpu`, skips `wait_idle()`, and drops the session's `Arc<dyn HostGpu>` handle immediately without waiting on a busy or stalled GPU queue.
   - Any subsequent `HostGpu` calls from the guest thread return `Err(GpuError::DeviceLost)` immediately; any in-flight call finishes holding its own cloned `Arc<dyn HostGpu>`.
4. Take `audio_stream` and `join_handle` and spawn `"nyxia-guest-reaper"` (unchanged) to drop `audio_stream` and join `join_handle` off the UI thread.
5. Transition `state` from `Starting` / `Running` to `Stopped` (preserving `Failed` and `Diagnostics`, unchanged).

> **Race & idempotency:** `SessionHostGpu::shutdown_quiesce` is idempotent.
> - If `stop()` runs first while the session is active, `stop()` revokes with `quiesce = false`, the guest exits promptly, and `SessionHostShutdownGuard::drop` becomes a no-op returning `false`.
> - If the session exits on its own (clean exit, load error, or fault without live threads) before `stop()` runs, `SessionHostShutdownGuard` runs `shutdown_quiesce(true)` (`wait_idle()` called once, then `inner` dropped) and clears `session_host_slot`; a later `stop()` / `Drop` sees `None` and is a no-op.
> - Because `D3D12RuntimeContext` wraps `Arc<SessionHostGpu>` (not raw `VkHost`), even if `d3d_ctx` is intentionally forgotten on a fault with live threads, `inner` is still released once revoked and no in-flight call remains.

#### `SessionHostShutdownGuard`
Place a small local RAII guard in `runtime.rs` (matching `boot_cli.rs`):
```rust
struct SessionHostShutdownGuard {
    host: Option<Arc<SessionHostGpu>>,
    slot: Arc<Mutex<Option<Arc<SessionHostGpu>>>>,
    quiesce: bool,
}

impl SessionHostShutdownGuard {
    fn shutdown_now(&mut self, quiesce: bool) {
        if let Some(host) = self.host.take() {
            host.shutdown_quiesce(quiesce);
            let mut slot = self.slot.lock().unwrap_or_else(|p| p.into_inner());
            if slot.as_ref().is_some_and(|cur| Arc::ptr_eq(cur, &host)) {
                *slot = None;
            }
        }
    }
}

impl Drop for SessionHostShutdownGuard {
    fn drop(&mut self) {
        self.shutdown_now(self.quiesce);
    }
}
```
Note: compare with `Arc::ptr_eq` before clearing `slot` so a guard can never accidentally clear a different handle.

---

### 2. Thread Stack, Stack Guarantee, and Exception Dispatch

- In `LaunchSession::spawn_session`, configure `"nyxia-guest-runtime"` with `.stack_size(8 * 1024 * 1024)`.
- In `run_homebrew_demo_cli`, configure `"nyxia-homebrew-cli"` with `.stack_size(8 * 1024 * 1024)` and pass a local `Arc::new(Mutex::new(None))` session-host slot.
- Add a tiny local helper in `runtime.rs`:
  ```rust
  #[cfg(all(windows, target_arch = "x86_64"))]
  fn ensure_guest_stack_guarantee() {
      #[link(name = "kernel32")]
      unsafe extern "system" {
          fn SetThreadStackGuarantee(stack_size_in_bytes: *mut u32) -> i32;
      }
      let mut guarantee: u32 = 20_480;
      // SAFETY: `guarantee` is a valid mutable `u32` out-parameter reserving stack headroom for VEH handling.
      unsafe {
          let _ = SetThreadStackGuarantee(&mut guarantee);
      }
  }

  #[cfg(not(all(windows, target_arch = "x86_64")))]
  fn ensure_guest_stack_guarantee() {}
  ```
  Call `ensure_guest_stack_guarantee()` at the start of the `"nyxia-guest-runtime"` and `"nyxia-homebrew-cli"` thread closures (and keep `boot_cli.rs`'s private `veh` module untouched).
- In `run_session_inner`, before loading or executing guest code:
  ```rust
  #[cfg(all(windows, target_arch = "x86_64"))]
  let guest_exception_dispatch = Some(nyxia_hle::HostExceptionDispatchGuard::install());
  ```
  (On non-Windows / non-`x86_64`, no guard is needed; `HostExceptionDispatchGuard` itself is already a no-op outside Windows `x86_64`.)

---

### 3. Entry Resolution, Module Search Dirs, and Multi-Module Import Pre-Check

#### Entry executable resolution
Replace the body of `resolve_guest_executable(vfs: &dyn TitleVfs) -> Result<String>` with calls to the shared `boot_cli` helpers:
```rust
fn resolve_guest_executable(vfs: &dyn TitleVfs) -> Result<String> {
    let all_files = crate::boot_cli::collect_vfs_files_sorted(vfs)?;
    crate::boot_cli::resolve_entry_executable(vfs, &all_files, None)
}
```
This immediately supports:
- `MicrosoftGame.config` in subdirectories (shallowest first, lexicographical tie-break),
- XML comment stripping and multiple `<Executable Name="..."/>` candidates,
- resolving relative `<Executable>` paths against `parent_dir(config_path)` and verifying existence with `vfs.stat`,
- deterministic fallback to the first `.exe` anywhere in the VFS tree.

Keep `parse_executable_from_config` only if an existing test calls it — or update `parses_microsoft_game_config_executable` to test the shared helper (either keeps tests clean; removing dead duplicate code is preferred once verified).

#### Module search directory
After creating `kernel` and registering `d3d12_export_table()`:
```rust
let entry_dir = crate::boot_cli::parent_dir(&exe_vfs_path);
if !entry_dir.is_empty() {
    kernel
        .modules()
        .add_search_dir(entry_dir)
        .map_err(|e| anyhow!("add module search dir '{entry_dir}': {e}"))?;
}
```

#### Import pre-check via `dry_run_load_plan_from_vfs`
Why the current `inspect_unresolved_imports` is insufficient:
1. It parses only the entry executable and misses transitive dependencies (`exe -> a.dll -> b.dll`).
2. It skips **every** import from a DLL whose raw filename succeeds in `vfs.stat`, even if the DLL is missing a required export or fails to satisfy its own imports.
3. It does not apply `normalize_path` or `.dll` suffix variants like `resolve_vfs_module_path` does.

New `inspect_unresolved_imports` design:
- Keep returning `Result<Option<PeImportDiagnostics>>` so `ui.rs`'s existing `RuntimeState::Diagnostics(diag)` view works unchanged.
- Compute `let search_dirs = crate::boot_cli::collect_search_dirs(exe_path);`.
- Call `let plan = nyxia_hle::dry_run_load_plan_from_vfs(vfs, exe_path, registry, &search_dirs)?;`.
- Also parse `exe_bytes` via `PeImage::parse(exe_bytes)?` for `entry_point_rva`, `image_base`, `sections`, and top-level `imported_dlls` summary.
- If `plan.delay_missing_count > 0`, log a non-fatal warning (`push_log(logs, format!("Note: {} missing delay-load import(s) (non-fatal)", plan.delay_missing_count))`).
- Gate diagnostics strictly on `!plan.is_ready()` (i.e., `!plan.missing_eager_imports.is_empty()`), so optional/uncalled delay-load imports never block launching a title:
  - Map each `(importer, dll, symbol)` in `plan.missing_eager_imports` to:
    - `(dll, symbol)` when `importer == plan.entry_module_name`,
    - `(format!("{dll} (via {importer})"), symbol)` for transitive sibling DLLs.
  - Return `Ok(Some(PeImportDiagnostics { ... }))` when unresolved eager imports exist; otherwise `Ok(None)`.

---

### 4. Host Init, `set_com_vtable_slot_wrapper`, Static TLS, and Fault-Isolated Execution

#### Refactor `run_session_inner` with a testability seam
Replace `(device: Option<usize>, validation: bool)` in `run_session_inner` with a generic `init_host` closure and `session_host_slot`:
```rust
fn run_session_inner<F>(
    title_path: Option<PathBuf>,
    init_host: F,
    frame_sink: &Arc<FrameSink>,
    input_target: &Mutex<Option<Arc<VirtualInput>>>,
    logs: &Arc<Mutex<Vec<String>>>,
    state: &Arc<Mutex<RuntimeState>>,
    frame_cap: &Arc<AtomicU8>,
    session_host_slot: &Arc<Mutex<Option<Arc<SessionHostGpu>>>>,
) -> Result<()>
where
    F: FnOnce() -> Result<Arc<dyn HostGpu>>,
```
Because `init_host` is invoked **only after** VFS mount, entry executable resolution, and import pre-check pass, diagnostics-only launches never initialize Vulkan.

Production wrapper (`run_session_thread`):
- Computes `validation_errors()` baseline before calling `run_session_inner` with:
  ```rust
  || {
      let vk_ctx = GantryContext::new(validation, device, None)
          .map_err(|e| anyhow!("Vulkan 1.3 initialization failed: {e}"))?;
      let host: Arc<dyn HostGpu> = Arc::new(
          VkHost::new(vk_ctx).map_err(|e| anyhow!("Gantry VkHost creation failed: {e}"))?,
      );
      Ok(host)
  }
  ```
- Updates `val_errs`, pushes final log / transitions `RuntimeState::Failed` (unless `RuntimeState::Diagnostics(_)`), and calls `frame_sink.request_stop()`.

Test wrapper (`#[cfg(test)] run_session_with_host`):
- Accepts `raw_host: Arc<dyn HostGpu>` and delegates to the exact same `run_session_thread_with_init` helper with `|| Ok(raw_host)`, reusing 100% of production lifecycle, logging, state-transition, and teardown code without any `#[cfg(test)]` branches inside `run_session_inner`.

#### Exact execution & teardown order inside `run_session_inner`
1. Mount VFS (title path or built-in homebrew `.szvd`).
2. `exe_vfs_path = resolve_guest_executable(&*vfs)?`.
3. Read `exe_bytes`, build registry via `crate::boot_cli::build_full_hle_registry()`.
4. Run `inspect_unresolved_imports(...)`. If `Some(diag)`, set `RuntimeState::Diagnostics(diag)` and return `Ok(())` (never calls `init_host`).
5. Call `nyxia_d3d12::set_com_vtable_slot_wrapper(nyxia_hle::tls_bridge::wrap_host_thunk);`.
6. Call `let raw_host = init_host()?;`, wrap in `Arc::new(SessionHostGpu::new(raw_host))`, publish into `session_host_slot`, and construct:
   ```rust
   let mut session_host_guard = SessionHostShutdownGuard {
       host: Some(Arc::clone(&session_host)),
       slot: Arc::clone(session_host_slot),
       quiesce: true,
   };
   ```
7. Update `RuntimeState::Running { adapter_name }` using `session_host.adapter_info().name.clone()`.
8. Create `kernel`, register `d3d12_export_table()`, install `guest_paced_sleep` (homebrew only) and `_paced_reset`, register `entry_dir` via `add_search_dir`, publish `kernel.input()` into `input_target`.
9. Build `d3d_ctx = build_d3d12_runtime_context(Arc::clone(&session_host) as Arc<dyn HostGpu>, Arc::clone(frame_sink), Some(event_signaler), &kernel)`.
10. Enter `_kernel_guard = KernelContext::enter(&kernel)` and `_d3d_guard = d3d_ctx.enter()`.
11. Install `guest_exception_dispatch` (`HostExceptionDispatchGuard::install()` on Windows `x86_64`).
12. Enter `_tls_guard = kernel.modules().enter_guest_static_tls().with_context(|| ...)?`.
13. Load module:
    ```rust
    let load_opts = LoadOptions {
        resolve_delay_imports: true,
        ..LoadOptions::default()
    };
    let loaded = match unsafe { kernel.load_module(&exe_vfs_path, Some(load_opts)) } {
        Ok(img) => img,
        Err(e) => {
            unsafe { kernel.unload_modules() };
            return Err(e).with_context(|| format!("load PE32+ executable {exe_vfs_path}"));
        }
    };
    ```
14. Check `if loaded.entry_point_rva() == 0`:
    - `unsafe { kernel.unload_modules() };`
    - return `Err(anyhow!("entry executable '{exe_vfs_path}' has no entry point (AddressOfEntryPoint == 0)"))`.
15. Execute entry point passing `loaded.base() as u64` in `RCX` (Win64 convention):
    - *Compatibility check:* `build_homebrew_guest_pe()` starts by zeroing `ecx` without reading it, so passing `loaded.base() as u64` instead of `0` preserves homebrew demo behavior identically.
    ```rust
    let entry_base = loaded.base() as u64;
    let outcome = unsafe { loaded.call_entry_u64_catching_faults(entry_base) };
    ```
16. Handle all three outcomes:
    - **`Ok(GuestEntryOutcome::Exited(code))`:**
      - `unsafe { kernel.unload_modules() };`
      - `push_log(logs, format!("Guest returned exit code {code}"));`
      - Drop guards in normal reverse order (`_tls_guard`, `guest_exception_dispatch`, `_d3d_guard`, `_kernel_guard`, `d3d_ctx`, `kernel`, `_paced_reset`), then `session_host_guard.shutdown_now(true)` (calls `wait_idle()` once and drops `inner`).
      - Return `Ok(())`.
    - **`Ok(GuestEntryOutcome::Faulted { exception_code, rip })`:**
      - Compute `fault_rva = nyxia_hle::lookup_module_base_for_pc(rip).map(|base| rip.saturating_sub(base))`.
      - Query `let thread_summary = kernel.handles().try_thread_summary();`.
      - Compute live-thread predicate (matching `boot_cli.rs`):
        ```rust
        let has_live_threads = thread_summary.table_contended
            || thread_summary.running > 0
            || thread_summary.suspended > 0
            || thread_summary.unknown > 0
            || thread_summary.created > thread_summary.exited as u64;
        ```
      - Format sanitized diagnostic using `crate::boot_cli::fault_exception_name(exception_code)` and optional `rva=0x{rva:X}` (no raw absolute host pointers in UI-facing logs or `RuntimeState::Failed`).
      - Push fault message + compact thread summary counts (`running`, `suspended`, `exited`, `created`, `table_contended`) via `push_log`.
      - If `!has_live_threads`:
        - Call `kernel.unload_without_detach()` (never invoke `DllMain(DLL_PROCESS_DETACH)` or TLS detach callbacks after an unhandled fault).
        - Let `_tls_guard`, `guest_exception_dispatch`, `_d3d_guard`, `_kernel_guard`, `d3d_ctx`, `kernel` drop cleanly.
        - `session_host_guard.shutdown_now(true)` (calls `wait_idle()` once and drops `inner`).
      - If `has_live_threads`:
        - **Do NOT** call `unload_modules()` or `unload_without_detach()`.
        - Call `session_host_guard.shutdown_now(false)` (non-blocking revoke, skips `wait_idle()`, clears `session_host_slot`).
        - Drop `_tls_guard` (restores only this exiting thread's TLS) and `_kernel_guard` (thread-local context guard) and `_paced_reset`.
        - `std::mem::forget(_d3d_guard);`
        - `std::mem::forget(d3d_ctx);`
        - `std::mem::forget(kernel);`
        - Also `std::mem::forget(guest_exception_dispatch);` on Windows `x86_64` — conservative tradeoff for a long-lived GUI process so a leaked guest thread faulting later cannot crash the host UI. (Note: `boot_cli.rs` drops it on the outer thread after process probe exit; in a persistent GUI process keeping the shim installed while a leaked thread may still exist is safer.)
      - Return `Err(anyhow!("{fault_msg}"))` so `run_session_thread` transitions `RuntimeState` to `RuntimeState::Failed(...)`.
    - **`Err(e)`:**
      - `unsafe { kernel.unload_modules() };`
      - Return `Err(e).with_context(|| format!("execute {exe_vfs_path}"))`.

---

## Clean-Room Synthetic Unit Test Plan

All tests use synthetic in-memory/tempdir PE32+ images and a counting `HostGpu` wrapper around `gantry_host_api::mock::MockHost` (tracking `wait_idle_calls: Arc<AtomicUsize>` and `dropped: Arc<AtomicBool>`). Zero GPU hardware or title data required.

1. **`fault_transitions_to_failed_skips_detach_and_quiesces_host`** (`#[cfg(all(windows, target_arch = "x86_64"))]`)
   - Build a synthetic `.szvd` containing:
     - A sibling DLL whose `DllMain` increments an atomic counter on `DLL_PROCESS_ATTACH` and a second atomic counter on `DLL_PROCESS_DETACH`.
     - An entry `.exe` importing a harmless symbol from that DLL whose entry point executes a software breakpoint (`int 3` / `0xCC`) followed by `ret`.
   - Run `run_session_with_host(...)` with the counting mock `HostGpu`.
   - Assert:
     - `attach_count == 1` and `detach_count == 0` (`unload_without_detach` skipped `DLL_PROCESS_DETACH`).
     - `RuntimeState` is `RuntimeState::Failed(msg)` containing `"EXCEPTION_BREAKPOINT"` (and `"rva="` since the fault is inside the guest image), with no absolute host addresses.
     - `frame_sink.is_stop_requested() == true`.
     - `session_host_slot` is `None`.
     - `wait_idle_calls == 1` and `dropped == true` (inner `HostGpu` quiesced once and dropped).

2. **`launch_session_stop_revokes_session_host_without_blocking`**
   - Wrap a mock `HostGpu` that signals a channel when a method is invoked (or simply stays alive inside `SessionHostGpu`).
   - Construct a `LaunchSession` holding `session_host = Some(Arc::clone(&wrapped_host))`, `state = Running`, and a worker join handle parked on `frame_sink.wait_for_frame` / stop flag (never calling Vulkan).
   - Call `session.stop()` and measure completion.
   - Assert:
     - `wrapped_host.is_revoked() == true`.
     - `wait_idle_calls == 0` (`shutdown_quiesce(false)` skipped `wait_idle()`).
     - `session_host` slot is `None`.
     - `frame_sink.is_stop_requested() == true`.
     - `RuntimeState` is `RuntimeState::Stopped`.
     - `stop()` returned immediately without blocking on the guest thread.

3. **`subdir_config_and_sibling_vfs_dll_pass_import_precheck`**
   - Build a synthetic loose directory or `.szvd` with:
     - A nested `MicrosoftGame.config` (e.g., `Content/MicrosoftGame.config`) containing an XML comment and `<Executable Name="Bin\app.exe"/>`.
     - `Content/Bin/app.exe` eagerly importing an exported symbol from `sibling.dll` and optionally delay-importing a missing symbol from `optional_missing.dll`.
     - `Content/Bin/sibling.dll` exporting the required symbol (no missing eager imports).
   - Assert:
     - `resolve_guest_executable(&vfs)` returns `"Content/Bin/app.exe"`.
     - `inspect_unresolved_imports(...)` returns `Ok(None)` (sibling VFS DLL satisfies eager import; missing delay-load import does not block launch).
   - Add a second sub-case where `sibling.dll` omits the imported symbol and a third sub-case where `sibling.dll` eagerly imports a missing symbol from `missing_leaf.dll`, and assert `inspect_unresolved_imports(...)` returns `Ok(Some(diag))` listing `sibling.dll` / `missing_leaf.dll (via sibling)` and the missing symbol (verifying transitive/export checking works rather than blindly skipping existing DLL filenames).

4. **Regression check on existing tests + homebrew via `run_session_with_host`**
   - Keep `homebrew_nyxs_compiles_to_spirv_cleanly`, `homebrew_guest_pe_parses_cleanly`, `homebrew_pe_executes_on_mock_host` (calling `kernel.unload_modules()` on exit so subsequent in-process tests can reuse the synthetic homebrew `ImageBase`), `kernel_virtual_allocation_query_reports_full_allocation_geometry`, `guest_resource_allocator_adapter_maps_hle_outcomes`, and `d3d_context_builder_composes_and_committed_resource_calls_title_hooks` green.
   - Add a lightweight `run_session_with_host` homebrew run (with `title_path = None`): stop once frame 1 arrives, assert `RuntimeState::Running` observed, `frame_sink.latest_frame()` matches `DEMO_WIDTH x DEMO_HEIGHT`, and the counting mock `HostGpu` was quiesced (`wait_idle_calls == 1`) and dropped cleanly.

---

## Verification Steps (for Implementer)

1. `cargo test -p nyxia-app` (confirms all new synthetic tests and existing `runtime.rs` / `boot_cli.rs` tests pass).
2. `cargo clippy -p nyxia-app --all-targets -- -D warnings` (or crate lint gate).
3. Cross-platform cfg audit: confirm `SetThreadStackGuarantee` and `HostExceptionDispatchGuard` remain cleanly gated under `#[cfg(all(windows, target_arch = "x86_64"))]` and `fault_exception_name` compiles on headless Linux.
4. Confirm `git diff --stat` touches only `crates/nyxia-app/src/runtime.rs` (and visibility-only lines in `crates/nyxia-app/src/boot_cli.rs`) — zero edits under `crates/nyxia-d3d12/`.

---

## Clean-Room & Privacy Checklist

- Zero title names or title-specific identifiers.
- Zero raw host addresses, bytecode sizes, machine paths, or session IDs.
- Zero pinned live test counts.
- All synthetic test binaries are constructed from minimal clean-room PE32+ fixtures.
