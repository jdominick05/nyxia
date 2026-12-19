# Boot-Probe Hardening Plan (Issue #205)

Graceful unhandled guest-fault recovery and deterministic Vulkan teardown for `--boot-probe` (with reusable GPU revocation for future GUI launcher sessions).

## Scope & Goals

Two independent, composable pillars:

1. **Pillar 1 — Revocable `SessionHostGpu` (`nyxia-d3d12`):** Wrap the session's `Arc<dyn HostGpu>` in a revocable proxy so `--boot-probe` (and future GUI sessions) can deterministically quiesce and drop `VkHost` (`vkDestroyDevice`) on every exit path — even if guest code leaks D3D12 COM objects — while guaranteeing zero deadlock and non-blocking revocation on timeout.
2. **Pillar 2 — Opt-in unhandled guest-fault recovery (`nyxia-hle` + `nyxia-app`):** Provide an opt-in scoped entry-point API that catches real OS unhandled faults on guest RIPs via the existing top-level `SetUnhandledExceptionFilter` bridge, redirects the Win64 `CONTEXT` back to the `GuestJumpBuf` landing pad, preserves exact host/guest TLS (`gs:[0x58]`) invariants, skips `DllMain(DLL_PROCESS_DETACH)` after a crash, finalizes `--dump-first-frame`, writes `--probe-summary-json` with `status: "FAULTED"`, and exits non-zero cleanly without aborting the process.

Out of scope for this slice:
- Fault recovery inside `DllMain(DLL_PROCESS_ATTACH)` or static TLS callbacks (tracked as optional follow-up).
- Changing default `run_guest_entry`, `LoadedImage::call_entry_u64`, or `dispatch_unhandled_exception_filter` behavior when opt-in recovery is not armed.
- Changing `TIMEOUT` CLI exit status (stays `Ok(())` with `status: "TIMEOUT"`).
- Modifying `D3D12RuntimeContext.host` field type (stays `Arc<dyn HostGpu>`).

---

## Pillar 1 — Revocable `SessionHostGpu`

### File Changes
- **New:** `crates/nyxia-d3d12/src/session_host.rs`
- **Edit:** `crates/nyxia-d3d12/src/lib.rs` (add `pub mod session_host;` and `pub use session_host::SessionHostGpu;`)
- **Edit:** `crates/nyxia-app/src/boot_cli.rs` (wrap `VkHost` in `SessionHostGpu`, add `SessionHostShutdownGuard`, call `shutdown_quiesce` on every exit path)

### Struct & Lifetime Design

```rust
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use gantry_host_api::device::{AdapterInfo, DeviceInfo, Features};
use gantry_host_api::{BufferId, GpuError, GpuResult, HostGpu, HostToken, MappedRange};

static NEXT_SESSION_HOST_TOKEN: AtomicU64 = AtomicU64::new(0x5345_5353_0000_0001);

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct MappingKey {
    buffer: BufferId,
    offset: u64,
    len: u64,
    address: usize,
}

struct ActiveMapping {
    inner: Arc<dyn HostGpu>,
    inner_token: HostToken,
}

pub struct SessionHostGpu {
    revoked: AtomicBool,
    inner: Mutex<Option<Arc<dyn HostGpu>>>,
    adapter_info: AdapterInfo,
    features: Features,
    cached_device_info: DeviceInfo,
    session_token: HostToken,
    active_mappings: Mutex<HashMap<MappingKey, ActiveMapping>>,
}
```

### Public API

```rust
impl SessionHostGpu {
    /// Wrap `inner`, caching static metadata (`adapter_info`, `features`, and
    /// fallback `device_info`) and assigning a unique `HostToken`.
    #[must_use]
    pub fn new(inner: Arc<dyn HostGpu>) -> Self;

    /// Returns `true` after `shutdown` / `shutdown_quiesce` has revoked the session.
    #[must_use]
    pub fn is_revoked(&self) -> bool;

    /// Revoke future calls, attempt `wait_idle()` (ignoring errors), and drop the
    /// session's reference to the inner `HostGpu`. Returns `true` on the first call
    /// that revoked the session, `false` on subsequent calls.
    pub fn shutdown(&self) -> bool {
        self.shutdown_quiesce(true)
    }

    /// Revoke future calls and drop the session's reference to the inner `HostGpu`.
    /// When `quiesce` is `true`, calls `inner.wait_idle()` (ignoring any `Err`) before
    /// dropping `inner`. When `quiesce` is `false` (timeout / live detached worker),
    /// skips `wait_idle()` so shutdown is strictly non-blocking.
    pub fn shutdown_quiesce(&self, quiesce: bool) -> bool;

    #[cfg(test)]
    pub(crate) fn active_mapping_count(&self) -> usize;
}
```

### Critical Soundness & Deadlock Invariants

1. **Never hold `self.inner` lock across a forwarded call:**
   ```rust
   fn inner_arc(&self) -> Option<Arc<dyn HostGpu>> {
       if self.revoked.load(Ordering::Acquire) {
           return None;
       }
       self.inner
           .lock()
           .unwrap_or_else(|e| e.into_inner())
           .clone()
   }

   fn require_inner(&self) -> GpuResult<Arc<dyn HostGpu>> {
       self.inner_arc().ok_or(GpuError::DeviceLost)
   }
   ```
   A detached worker blocked inside `wait_fence` or `submit` never holds `self.inner`, so `shutdown_quiesce(false)` completes in nanoseconds without blocking.

2. **Idempotent revocation ordering in `shutdown_quiesce(quiesce)`:**
   ```rust
   pub fn shutdown_quiesce(&self, quiesce: bool) -> bool {
       let taken = {
           let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
           let inner = guard.take();
           if inner.is_some() {
               self.revoked.store(true, Ordering::Release);
           }
           inner
       };
       let Some(inner) = taken else {
           return false;
       };
       if quiesce {
           let _ = inner.wait_idle();
       }
       drop(inner);
       true
   }
   ```
   If no `Arc` clone is currently in flight (or held in `active_mappings`), `drop(inner)` destroys `VkHost` (`vkDestroyDevice`) synchronously right here — even if guest code leaked `ID3D12Device`, `ID3D12CommandQueue`, `ID3D12Resource`, or `ID3D12Fence` COM objects, because those objects only hold `Arc<SessionHostGpu>`.

3. **Sound `map_buffer` / `unmap_buffer` lifetime across concurrent `shutdown()`:**
   `MappedRange<'a>` borrows `&'a self`, so `SessionHostGpu::map_buffer` cannot simply re-borrow a local `Arc<dyn HostGpu>` and drop it before returning `MappedRange<'_>` (that would risk use-after-free if another thread calls `shutdown()` while the range is live).
   - `map_buffer(&self, buffer, offset, size)`:
     1. `let inner = self.require_inner()?;` (mutex dropped immediately).
     2. `let inner_range = inner.map_buffer(buffer, offset, size)?;`.
     3. Copy `key = MappingKey { buffer: inner_range.buffer(), offset: inner_range.offset(), len: inner_range.len(), address: inner_range.address() }` and `inner_token = inner_range.host()`.
     4. Drop `inner_range` (no `Drop` impl — pure POD + `PhantomData`).
     5. Insert `(key, ActiveMapping { inner, inner_token })` into `self.active_mappings` (brief lock, dropped immediately).
     6. Return `Ok(unsafe { MappedRange::new(key.buffer, key.offset, key.len, key.address, self.session_token) })`.
   - `unmap_buffer(&self, range)`:
     1. If `range.host() != self.session_token`, return immediately (ignore foreign range per `HostToken` contract).
     2. Remove `key` from `self.active_mappings` (brief lock, dropped immediately).
     3. If found: reconstruct `inner_range = unsafe { MappedRange::new(key.buffer, key.offset, key.len, key.address, entry.inner_token) }`, call `entry.inner.unmap_buffer(inner_range)`, then drop `entry.inner`.
   - Note: `self.inner` and `self.active_mappings` are **never** locked simultaneously. `shutdown_quiesce` never touches `self.active_mappings`. Even if `shutdown_quiesce` races with a live mapping, the mapping's `Arc<dyn HostGpu>` stays alive until `unmap_buffer` completes and then drops cleanly.
   - `SessionHostGpu`'s `session_token` is assigned from a monotonic process-wide `AtomicU64` (`NEXT_SESSION_HOST_TOKEN`, starting at `0x5345_5353_0000_0001`), ensuring uniqueness across all live `SessionHostGpu` instances and avoiding collisions with low inner mock tokens. (`unmap_buffer` checks `range.host() != self.session_token` before looking up `active_mappings`.)
   - `Arc::ptr_eq` in `crates/nyxia-d3d12/src/queue.rs` (`validate_presentable_resource`) continues to work unchanged because both `D3D12RuntimeContext` and every created resource share the same `Arc<SessionHostGpu>`.

4. **Cached metadata getters (lock-free, never fail after shutdown):**
   - `adapter_info(&self) -> &AdapterInfo`: returns `&self.adapter_info`.
   - `features(&self) -> &Features`: returns `&self.features`.
   - `device_info(&self) -> DeviceInfo`: returns `self.inner_arc().map_or(self.cached_device_info, |h| h.device_info())`.
   - `host_memory_import_alignment(&self) -> Option<u64>`: returns `self.inner_arc().and_then(|h| h.host_memory_import_alignment())` (returns `None` after revocation so callers do not attempt `import_host_buffer`).

5. **Unit-returning methods (no-op after revocation):**
   All `destroy_*` methods (`destroy_buffer`, `destroy_texture`, `destroy_texture_view`, `destroy_descriptor_heap`, `destroy_root_signature`, `destroy_graphics_pipeline`, `destroy_compute_pipeline`, `destroy_command_list`, `destroy_fence`, `destroy_swapchain`, `destroy_query_heap`, `destroy_tile_pool`, `destroy_heap`) and `descriptors_written` forward when `self.inner_arc()` is `Some(inner)`, and return `()` cleanly when `None`.

6. **Complete `HostGpu` trait coverage (all 106 methods):**
   Every single required (63) and RFC 0009/0010/0012/0013/0014/0021 default growth (43) method **must** be explicitly overridden on `SessionHostGpu` so default bodies never mask forwarded capabilities with `GpuError::Unsupported(...)`, and every `GpuResult<T>` method returns `Err(GpuError::DeviceLost)` once revoked:
   - **Device (3):** `adapter_info`, `device_info`, `features`
   - **Buffers (6):** `create_buffer`, `destroy_buffer`, `buffer_desc`, `buffer_address`, `map_buffer`, `unmap_buffer`
   - **Textures & views (5):** `create_texture`, `destroy_texture`, `texture_desc`, `create_texture_view`, `destroy_texture_view`
   - **Descriptors (5):** `create_descriptor_heap`, `destroy_descriptor_heap`, `write_descriptors`, `copy_descriptors`, `descriptors_written`
   - **Pipelines (6):** `create_root_signature`, `destroy_root_signature`, `create_graphics_pipeline`, `destroy_graphics_pipeline`, `create_compute_pipeline`, `destroy_compute_pipeline`
   - **Command lists (26):** `create_command_list`, `destroy_command_list`, `begin_command_list`, `end_command_list`, `reset_command_list`, `barriers`, `copy_buffer`, `copy_texture`, `copy_buffer_to_texture`, `copy_texture_to_buffer`, `clear_render_target`, `clear_depth_stencil`, `begin_render_pass`, `end_render_pass`, `set_viewports`, `set_scissors`, `bind_graphics_pipeline`, `bind_compute_pipeline`, `set_root_constants`, `set_root_descriptor`, `set_descriptor_table`, `set_vertex_buffers`, `set_index_buffer`, `draw`, `draw_indexed`, `dispatch`
   - **Fences & submission (6):** `create_fence`, `destroy_fence`, `fence_value`, `submit`, `wait_fence`, `wait_idle`
   - **Swapchain (6):** `create_swapchain`, `destroy_swapchain`, `swapchain_info`, `acquire_next_image`, `present`, `resize_swapchain`
   - **Indirect draws (3):** `draw_indirect`, `draw_indexed_indirect`, `dispatch_indirect`
   - **Queries & timestamps (7):** `create_query_heap`, `destroy_query_heap`, `reset_queries`, `begin_query`, `end_query`, `resolve_queries`, `write_timestamp`
   - **Mesh shaders (4):** `create_mesh_pipeline`, `draw_mesh_tasks`, `create_mesh_pipeline_ex`, `draw_mesh_tasks_indirect`
   - **Sparse resources (5):** `create_reserved_buffer`, `create_reserved_texture`, `create_tile_pool`, `destroy_tile_pool`, `update_tile_mappings`
   - **Global barriers (1):** `global_barriers`
   - **Memory commands (2):** `copy_memory`, `write_value`
   - **Value waits (1):** `wait_value`
   - **Selective depth/stencil clears (1):** `clear_depth_stencil_planes`
   - **Extended samplers (1):** `create_root_signature_ex`
   - **Descriptor heap roots (1):** `set_descriptor_heaps`
   - **Stencil reference (1):** `set_stencil_reference`
   - **Depth bounds (1):** `set_depth_bounds`
   - **Graphics subgroup-size pinning (1):** `create_graphics_pipeline_ex`
   - **Blend factor (1):** `set_blend_factor`
   - **Sparse render targets (1):** `begin_render_pass_ex`
   - **Multi/counted indirect dispatch (1):** `dispatch_indirect_ex`
   - **Host memory import (2):** `host_memory_import_alignment`, `import_host_buffer`
   - **Placed resources (6):** `buffer_memory_requirements`, `texture_memory_requirements`, `create_heap`, `destroy_heap`, `create_placed_buffer`, `create_placed_texture`
   - **Transfer clears & resolve (3):** `resolve_texture`, `fill_buffer`, `clear_color_texture`

   *Implementation note:* `ResourceInner::drop` for imported guest buffers already checks `if self.host.wait_idle().is_ok()` before calling `destroy_buffer` and `guest_allocation.free()`. Once `SessionHostGpu` is revoked, `wait_idle()` returns `Err(GpuError::DeviceLost)`, so a late-dropped imported resource safely skips both steps. Non-imported resources call `destroy_buffer` (no-op) and release guest allocations cleanly.

### `boot_cli.rs` Integration (Pillar 1)

1. `init_d3d12_runtime` wraps `VkHost` in `Arc::new(SessionHostGpu::new(vk_host))`, passes `Arc::clone(&session_host) as Arc<dyn HostGpu>` into `build_boot_d3d12_context`, and returns `Result<(Arc<D3D12RuntimeContext>, Arc<SessionHostGpu>, String)>`.
2. Add a small local RAII guard declared immediately after `d3d_ctx` and **before** `dump_guard` and `_d3d_guard`:
   ```rust
   struct SessionHostShutdownGuard {
       host: Option<Arc<SessionHostGpu>>,
       quiesce: bool,
   }
   impl SessionHostShutdownGuard {
       fn shutdown_now(&mut self, quiesce: bool) {
           if let Some(host) = self.host.take() {
               host.shutdown_quiesce(quiesce);
           }
       }
   }
   impl Drop for SessionHostShutdownGuard {
       fn drop(&mut self) {
           self.shutdown_now(self.quiesce);
       }
   }
   ```
   Declaration order guarantees reverse drop order: `_d3d_guard` -> `dump_guard` -> `session_host_guard` -> `d3d_ctx` -> `_kernel_guard`.
3. Exit-path behavior:
   - **Clean `Init` / `Entry` exit:** `quiesce = true` (`wait_idle()` + drop inner `VkHost`).
   - **Early error (`load_module`, `entry_point_rva == 0`, worker spawn error, worker disconnect):** `SessionHostShutdownGuard::drop` runs `shutdown_quiesce(true)`.
   - **Caught guest fault with no potentially-live secondary threads:** `unload_without_detach()` on worker, then `shutdown_quiesce(true)` after `handle.join()`.
   - **Caught guest fault with potentially-live secondary threads:** skip `unload_without_detach()`, call `session_host_guard.shutdown_now(false)`, forget `_d3d_guard` / `ctx` (same rule as timeout).
   - **Timeout:** call `session_host_guard.shutdown_now(false)` immediately before recording `LAST_TIMEOUT_PHASE_MS`; keep `std::mem::forget(_d3d_guard)` / `std::mem::forget(ctx)` so timeout never blocks on `PROCESS_CONTEXTS` or unmaps under the live worker.

---

## Pillar 2 — Opt-in Unhandled Guest-Fault Recovery

### File Changes
- **Edit:** `crates/nyxia-hle/src/exception_dispatch.rs` (`Win64RecoveryContext`, compile-time layout assertions, `is_writable_argument_range`, `ExceptionView.flags`, fault-recovery hook inside `dispatch_unhandled_exception_filter`, `write_guest_exit_context` helper)
- **Edit:** `crates/nyxia-hle/src/kernel.rs` (`GuestEntryOutcome`, `GuestJumpBuf` layout assertions, `GUEST_FAULT_RECOVERY_ARMED` & `GUEST_FAULT_INFO` TLS, `run_guest_entry_catching_faults`, `try_recover_unhandled_guest_fault`, `KernelContext::unload_without_detach`)
- **Edit:** `crates/nyxia-hle/src/modules.rs` (`ModuleManager::unload_without_detach`)
- **Edit:** `crates/nyxia-hle/src/loader.rs` (`LoadedImage::call_entry_u64_catching_faults`, shared `enter_entry_tls_guard` helper)
- **Edit:** `crates/nyxia-hle/src/lib.rs` (re-export `GuestEntryOutcome`, `run_guest_entry_catching_faults`)
- **Edit:** `crates/nyxia-app/src/boot_summary.rs` (add `BootProbeStatus::Faulted` -> `"FAULTED"`, schema v1 unchanged)
- **Edit:** `crates/nyxia-app/src/boot_cli.rs` (call `call_entry_u64_catching_faults`, handle `EntryWorkerOutcome::Faulted`, skip detach on fault, finalize dump & shutdown `SessionHostGpu`, write `FAULTED` JSON summary, return `Err` for non-zero CLI exit)

### Windows x64 `CONTEXT` Layout & Compile-Time Assertions

Extend `crates/nyxia-hle/src/exception_dispatch.rs` with documented Win64 `CONTEXT` offsets through `Xmm15` (no raw runtime addresses — strictly public Win64 ABI offsets):

```rust
pub(crate) const CONTEXT_AMD64: u32 = 0x0010_0000;
pub(crate) const CONTEXT_CONTROL: u32 = CONTEXT_AMD64 | 0x0001;
pub(crate) const CONTEXT_INTEGER: u32 = CONTEXT_AMD64 | 0x0002;
pub(crate) const CONTEXT_FLOATING_POINT: u32 = CONTEXT_AMD64 | 0x0008;
const EFLAGS_TF: u32 = 0x0100;
const EFLAGS_DF: u32 = 0x0400;

#[repr(C, align(16))]
#[derive(Debug, Clone, Copy)]
pub(crate) struct Win64RecoveryContext {
    pub(crate) prefix: Win64ContextPrefix, // 0x000..0x100
    pub(crate) _flt_header: [u8; 0x18],    // 0x100..0x118 (XSAVE_FORMAT header)
    pub(crate) flt_mx_csr: u32,            // 0x118..0x11C (XSAVE_FORMAT.MxCsr)
    pub(crate) _flt_mid: [u8; 0xE4],       // 0x11C..0x200 (ST/MM + Xmm0..Xmm5)
    pub(crate) xmm6_to_15: [[u8; 16]; 10], // 0x200..0x2A0 (Xmm6..Xmm15)
}
```

Compile-time assertions (`const _: () = { ... };`):
- Existing `Win64ContextPrefix` assertions plus:
  - `offset_of!(Win64ContextPrefix, mx_csr) == 0x34`
  - `offset_of!(Win64ContextPrefix, rbx) == 0x90`
  - `offset_of!(Win64ContextPrefix, rbp) == 0xA0`
  - `offset_of!(Win64ContextPrefix, rsi) == 0xA8`
  - `offset_of!(Win64ContextPrefix, rdi) == 0xB0`
  - `offset_of!(Win64ContextPrefix, r12) == 0xD8`
  - `offset_of!(Win64ContextPrefix, r13) == 0xE0`
  - `offset_of!(Win64ContextPrefix, r14) == 0xE8`
  - `offset_of!(Win64ContextPrefix, r15) == 0xF0`
- `Win64RecoveryContext` assertions:
  - `size_of::<Win64RecoveryContext>() == 0x2A0`
  - `align_of::<Win64RecoveryContext>() == 16`
  - `offset_of!(Win64RecoveryContext, flt_mx_csr) == 0x118`
  - `offset_of!(Win64RecoveryContext, xmm6_to_15) == 0x200`
- `GuestJumpBuf` assertions in `crates/nyxia-hle/src/kernel.rs` matching `define_guest_jump_asm!`:
  - `rbx == 0`, `rbp == 8`, `rdi == 16`, `rsi == 24`, `r12 == 32`, `r13 == 40`, `r14 == 48`, `r15 == 56`, `rsp == 64`, `rip == 72`, `xmm == 80`, `mxcsr == 240`.

### Opt-in Scoped API (`nyxia-hle`)

```rust
/// Outcome of executing a guest entry point with opt-in unhandled-fault recovery.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GuestEntryOutcome {
    /// Guest returned normally or exited via `ExitProcess`.
    Exited(u64),
    /// Guest hit an unhandled OS exception on a guest RIP and recovered to the landing pad.
    Faulted {
        exception_code: u32,
        rip: usize,
    },
}

/// Execute `f` inside an `ExitProcess` + opt-in unhandled-guest-fault landing pad.
pub fn run_guest_entry_catching_faults<F: FnOnce() -> u64>(f: F) -> GuestEntryOutcome;
```

In `crates/nyxia-hle/src/kernel.rs`:
- Add thread-locals:
  ```rust
  static GUEST_FAULT_RECOVERY_ARMED: Cell<bool> = const { Cell::new(false) };
  static GUEST_FAULT_INFO: Cell<Option<(u32, usize)>> = const { Cell::new(None) };
  ```
- **Nesting isolation (critical):**
  - Default `run_guest_entry` saves and sets `GUEST_FAULT_RECOVERY_ARMED = false` (restored on `ResetGuard::drop`). This ensures a nested `run_guest_entry` (e.g., `DllMain` invoked during a dynamic `LoadLibrary` inside `call_entry_u64_catching_faults`) never mis-recovers into the inner `run_guest_entry` as if it were an `ExitProcess`.
  - `run_guest_entry_catching_faults` saves `(prev_env, prev_armed, prev_fault_info)`, sets `(env = &mut buf, armed = true, fault_info = None)`, enters `GuestTlsExecScope::enter()`, calls `nyxia_hle_setjmp(&mut buf)`:
    - Returns `0` -> runs `f()` -> `Some(GuestEntryOutcome::Exited(ret))`.
    - Returns non-zero (`1`) -> drops `_exec_scope` immediately (restoring host TLS!), then checks `GUEST_FAULT_INFO`:
      - `Some((exception_code, rip))` -> `GuestEntryOutcome::Faulted { exception_code, rip }`.
      - `None` -> `GuestEntryOutcome::Exited(u64::from(GUEST_EXIT_CODE.get()))`.
  - `ResetGuard::drop` restores `(prev_env, prev_armed, prev_fault_info)`.
  - On non-`x86_64` targets, `run_guest_entry_catching_faults` returns `GuestEntryOutcome::Exited(f())`.
- Add `pub(crate) unsafe fn try_recover_unhandled_guest_fault(exception_code: u32, rip: usize, context_ptr: *mut c_void) -> bool`:
  1. Panic-free `try_with` checks on `GUEST_FAULT_RECOVERY_ARMED` (`true`) and `GUEST_EXIT_ENV` (non-null).
  2. Fail safe (`false`) if `context_ptr.is_null()` or `(context_ptr as usize) & 0xF != 0`.
  3. On Windows x86-64, verify at least `size_of::<Win64ContextPrefix>()` (`0x100`) bytes are writable via `is_writable_argument_range` (matching the existing `is_readable_argument_range` loop with `WRITABLE_PROTECT_MASK = PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY`).
  4. Read `context_flags`: require `(flags & (CONTEXT_AMD64 | CONTEXT_CONTROL | CONTEXT_INTEGER)) == (CONTEXT_AMD64 | CONTEXT_CONTROL | CONTEXT_INTEGER)`.
  5. Let `has_fp = (flags & CONTEXT_FLOATING_POINT) == CONTEXT_FLOATING_POINT`. If `has_fp`, verify full `size_of::<Win64RecoveryContext>()` (`0x2A0`) bytes are writable via `is_writable_argument_range` before mutating anything.
  6. Only after all checks succeed:
     - Record `GUEST_FAULT_INFO = Some((exception_code, rip))`.
     - Write `GuestJumpBuf` integer registers (`rbx, rbp, rdi, rsi, r12..r15`), `rsp`, `rip`, `mx_csr`, **`rax = 1`** (so `nyxia_hle_setjmp` returns `1`), and clear `EFLAGS_TF | EFLAGS_DF` in `eflags`.
     - Preserve `ContextFlags`, segment selectors (`SegCs..SegSs`), and debug registers (`Dr0..Dr7`).
     - If `has_fp`, write `flt_mx_csr = buf.mxcsr` (offset `0x118`) and `xmm6_to_15 = buf.xmm` (offset `0x200..0x2A0`).
     - Return `true`.
- In `crates/nyxia-hle/src/loader.rs`:
  - Factor out `fn enter_entry_tls_guard(&self) -> HleResult<Option<GuestStaticTlsGuard>>` shared by `call_entry_u64` and `call_entry_u64_catching_faults`.
  - `pub unsafe fn call_entry_u64_catching_faults(&self, arg: u64) -> HleResult<GuestEntryOutcome>` mirrors `call_entry_u64` exactly except invoking `crate::kernel::run_guest_entry_catching_faults(|| unsafe { entry(arg) })`.

### Exact Execution Order in `dispatch_unhandled_exception_filter`

Extend `ExceptionView` to retain `flags: u32` (already read from `ExceptionRecord.exception_flags`).

1. Invalid/null/misaligned `exception_info`, `exception_record`, or `context_record` -> return `EXCEPTION_CONTINUE_SEARCH` (fail safe before dereferencing `Win64ContextPrefix`).
2. `view.code == EXCEPTION_STACK_OVERFLOW` -> return `EXCEPTION_CONTINUE_SEARCH` (unchanged; never recover stack overflow).
3. Non-guest RIP (`lookup_module_base_for_pc_for_exception(view.rip).is_none()`) -> chain `previous_filter` (unchanged; never recover host RIP).
4. Compute `can_recover = (view.flags & EXCEPTION_NONCONTINUABLE) == 0` (fail safe if the OS flagged the exception non-continuable, avoiding a secondary `STATUS_NONCONTINUABLE_EXCEPTION`).
5. **Guest RIP dispatch cases:**
   - **Case A — Guest context has configured non-zero filter (`state.configured && state.filter != 0`):**
     1. Acquire `GuestDispatchGuard::try_enter()` (if reentrant, return `EXCEPTION_CONTINUE_SEARCH` unchanged).
     2. Invoke guest filter inside `GuestTlsExecScope::enter()`.
     3. If guest filter returns `EXCEPTION_CONTINUE_EXECUTION` (`-1`), return `-1` immediately (guest handled it; do **not** trigger recovery!).
     4. Otherwise, if `can_recover` and `try_recover_unhandled_guest_fault(view.code, view.rip, context_ptr)` returns `true`, return `EXCEPTION_CONTINUE_EXECUTION` (`-1`).
     5. Otherwise return the guest filter's mapped disposition (`0` or `1`, unknown -> `0`).
   - **Case B — Guest context has configured cleared filter (`state.configured && state.filter == 0`):**
     1. Do not call guest filter and do not chain `previous_filter`.
     2. If `can_recover` and `try_recover_unhandled_guest_fault(...)` returns `true`, return `EXCEPTION_CONTINUE_EXECUTION` (`-1`).
     3. Otherwise return `EXCEPTION_CONTINUE_SEARCH` (`0`).
   - **Case C — No active guest context or unconfigured filter (`state.is_none() || !state.configured`):**
     1. If `can_recover` and `try_recover_unhandled_guest_fault(...)` returns `true`, return `EXCEPTION_CONTINUE_EXECUTION` (`-1`).
     2. Otherwise chain `previous_filter` via `call_previous_host_filter_guarded`.

When opt-in fault recovery is **not** armed, `try_recover_unhandled_guest_fault` immediately returns `false`, so Cases A, B, and C behave **100% identically** to before.

### TLS Balance Verification (`gs:[0x58]` and `ThreadTlsSwapFrame.in_guest`)

Step-by-step trace across a real OS guest fault on the worker thread:

| Step | Execution Context | `frame.in_guest` | `gs:[0x58]` |
|---|---|---|---|
| 1. Worker starts | Host | (no frame) | `host_tls_ptr` |
| 2. `enter_guest_static_tls()` | Host | `0` | `host_tls_ptr` |
| 3. `run_guest_entry_catching_faults` enters `_exec_scope` (`prev_in_guest = 0`) | Guest | `1` | `guest_tls_ptr` |
| 4. `nyxia_hle_setjmp(&mut buf)` returns `0`; enters guest code | Guest | `1` | `guest_tls_ptr` |
| 5. Guest executes `INT 3` / AV; `DiagnosticVehGuard` runs (no Rust TLS) | Exception (stack/atomics only) | `1` | `guest_tls_ptr` |
| 6. `host_vectored_exception_shim`: `HostTlsEntryGuard` swaps `1 -> 0` (guest VEHs run in nested `GuestTlsExecScope`), drops restoring `0 -> 1` | Host -> Guest -> Host -> Guest | `1` | `guest_tls_ptr` |
| 7. `host_unhandled_exception_filter_shim`: `HostTlsEntryGuard` swaps `1 -> 0` | Host | `0` | `host_tls_ptr` |
| 8. Optional guest UEF runs inside `GuestTlsExecScope` (`0 -> 1`), returns `0`/`1`, drops (`1 -> 0`) | Host | `0` | `host_tls_ptr` |
| 9. `try_recover_unhandled_guest_fault` accesses Rust TLS safely under host TLS, rewrites `CONTEXT` with `rax = 1`, records `GUEST_FAULT_INFO` | Host | `0` | `host_tls_ptr` |
| 10. `HostTlsEntryGuard` drops in `host_unhandled_exception_filter_shim`, restoring `0 -> 1` and `guest_tls_ptr` | Returning to OS | `1` | `guest_tls_ptr` |
| 11. OS `NtContinue(ContextRecord, false)` resumes at `nyxia_hle_setjmp` return with `rax = 1` | Resumed at landing pad | `1` | `guest_tls_ptr` |
| 12. `_exec_scope` drops immediately (re-resolving current swap frame for refresh safety), restoring `prev_in_guest = 0` and `host_tls_ptr` | Host | `0` | `host_tls_ptr` |
| 13. Reads `GUEST_FAULT_INFO` under host TLS, returns `GuestEntryOutcome::Faulted { .. }`, `ResetGuard` restores prior env state | Host | `0` | `host_tls_ptr` |

*Nested callback note:* If a guest calls a host HLE thunk through `nyxia_guest_to_host_bridge` (`1 -> 0`) which invokes a guest callback inside `GuestTlsExecScope` (`0 -> 1`) and that callback faults, `NtContinue` jumps directly back to the outer `run_guest_entry_catching_faults` landing pad whose `_exec_scope` restores `prev_in_guest = 0` and `host_tls_ptr`. Intermediate Rust stack frames are skipped exactly as with `ExitProcess` (`nyxia_hle_longjmp`). This upholds the existing contract that no `Mutex` is held across guest callbacks.

### Safe Unmap Without Detach (`nyxia-hle`)

- Add `pub fn unload_without_detach(&self)` on `ModuleManager` (`crates/nyxia-hle/src/modules.rs`):
  ```rust
  pub fn unload_without_detach(&self) {
      let drained: Vec<_> = {
          let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
          guard.load_order.clear();
          guard.primary_module = None;
          guard.combined_exports = guard.base_exports.clone();
          guard.modules.drain().collect()
      };
      drop(drained);
  }
  ```
  - Never invokes `DllMain(DLL_PROCESS_DETACH)` or static TLS detach callbacks (no guest code runs after a crash).
  - Releases `self.state` lock before dropping `LoadedModuleRecord`s.
  - Existing `LoadedModuleRecord` field order drops `_seh_guard` (`RtlDeleteFunctionTable`) before `image` (`VirtualFree`).
- Add forwarding `pub fn unload_without_detach(&self)` on `KernelContext` (`crates/nyxia-hle/src/kernel.rs`).

### `boot_summary.rs` & `boot_cli.rs` Integration (Pillar 2)

1. **`crates/nyxia-app/src/boot_summary.rs`:**
   - Keep `BOOT_SUMMARY_SCHEMA_VERSION = 1` and all 14 top-level JSON keys in their exact order (strict privacy wall: no raw RIPs, host paths, or error strings in JSON).
   - Add `BootProbeStatus::Faulted` serializing as `"FAULTED"`, `as_str() -> "FAULTED"`.
   - For `Faulted`: `exit_code: None`, `entry: Some(entry_path)`, real `gpu_runtime`, `faults`, `hle`, `d3d12`, `frames_presented`, `first_frame_dumped`, `first_frame_dimensions`.

2. **`crates/nyxia-app/src/boot_cli.rs`:**
   - In the `BootStage::Entry` worker thread, call `entry_image.call_entry_u64_catching_faults(entry_base)`.
   - On `GuestEntryOutcome::Exited(code)`: existing behavior (`worker_ctx.unload_modules()`, `EntryWorkerOutcome::Exited { exit_code: code as i32 }`).
   - On `GuestEntryOutcome::Faulted { exception_code, rip }`:
     - Compute `fault_rva = lookup_module_base_for_pc(rip).map(|base| rip.saturating_sub(base))` while the module span is still registered.
     - Capture `thread_summary = worker_ctx.handles().try_thread_summary()`.
     - Determine `has_live_threads`:
       ```rust
       let has_live_threads = thread_summary.table_contended
           || thread_summary.running > 0
           || thread_summary.suspended > 0
           || thread_summary.unknown > 0
           || thread_summary.created > thread_summary.exited as u64;
       ```
       (Note: `created` is a monotonic counter, and guests may close handles before exit, so comparing `created > exited` fails safe.)
     - If `!has_live_threads`: call `worker_ctx.unload_without_detach()` (skips `DllMain(DLL_PROCESS_DETACH)` / TLS detach, unregisters `.pdata`, frees image).
     - If `has_live_threads`: skip unmapping so live secondary threads never fault on unmapped code/tables.
     - Send `EntryWorkerOutcome::Faulted { exception_code, rip, fault_rva, thread_summary }`.
   - On the parent thread receiving `EntryWorkerOutcome::Faulted`:
     - `let _ = handle.join();`
     - Append to `out`:
       - `Entry Point VA: 0x{entry_va:016X}`
       - `Registered .pdata Entries: {pdata_count}`
       - `Status: FAULTED (exception=0x{exception_code:08X} [{name}])` (with `rva=0x{rva:X}` when `fault_rva` is `Some`)
       - `append_thread_summary(&mut out, &thread_summary);`
       - `append_recent_hle_calls(&mut out);` (`recent_calls_appended = true`)
     - If `has_live_threads`: call `session_host_guard.shutdown_now(false)` and `std::mem::forget(_d3d_guard); drop(_kernel_guard); std::mem::forget(ctx);`.
     - If `!has_live_threads`: let `dump_guard` finalize, then `session_host_guard.shutdown_now(true)` (calls `wait_idle()` + drops `VkHost` -> `vkDestroyDevice`).
     - Set `status = BootProbeStatus::Faulted`, `exit_code = None`, and record `fault_exception_code = Some(exception_code)` in `BootProbeFacts`.
   - In `run_boot_probe_cli`:
     - For `facts.status == BootProbeStatus::Faulted`:
       1. Write `--probe-summary-json` with `status: "FAULTED"` (NOT `"ERROR"`).
       2. Emit `--dump-first-frame` warning to stderr in `Quiet` mode if dump failed.
       3. Render stdout per `verbosity` (`Normal` / `Quiet` / `Verbose`) and flush.
       4. Return `Err(anyhow::anyhow!("guest faulted during boot-probe entry (exception=0x{code:08X})"))` so the CLI exits non-zero cleanly without crashing.

---

## Test Plan

All tests use synthetic clean-room fixtures (no title data, no raw captured addresses, no machine paths).

### 1. `nyxia-d3d12` (`crates/nyxia-d3d12/src/session_host.rs`)
- **`session_host_forwards_metadata_and_methods_then_revokes`:**
  - Wrap a counting mock `HostGpu` (tracks `wait_idle_calls`, `drop_flag`, `in_flight` barrier).
  - Verify `adapter_info()`, `features()`, `device_info()` match before shutdown and remain valid after shutdown without panicking.
  - Verify `create_buffer` / `create_fence` / `submit` succeed before shutdown.
  - Hold a leaked extra `Arc<dyn HostGpu>` clone (simulating a leaked D3D12 COM object).
  - Call `shutdown()` -> returns `true`, `wait_idle_calls == 1`, `drop_flag == true` (inner host dropped immediately despite leaked wrapper `Arc`!).
  - Second `shutdown()` -> returns `false`, `wait_idle_calls` stays `1`.
  - Subsequent `GpuResult` calls (including RFC 0009/0010+ growth methods like `draw_indirect`, `create_query_heap`, `global_barriers`, `clear_depth_stencil_planes`, `fill_buffer`) return `Err(GpuError::DeviceLost)`; `destroy_*` calls are no-ops; `host_memory_import_alignment()` returns `None`.
- **`session_host_shutdown_no_quiesce_skips_wait_idle_and_does_not_deadlock`:**
  - Spawn a thread blocked inside a mock `wait_fence` (coordinated via channel/barrier).
  - Call `shutdown_quiesce(false)` from the main thread while the worker is blocked inside `inner`.
  - Assert `shutdown_quiesce(false)` returns immediately (`true`), `wait_idle_calls == 0`, `drop_flag == false` while worker is still inside `inner`, and `drop_flag == true` as soon as the blocked `wait_fence` is released!
  - Assert new calls from another thread immediately return `Err(GpuError::DeviceLost)`.
- **`session_host_map_unmap_survives_concurrent_shutdown_and_rejects_foreign_token`:**
  - Map a host-visible buffer through `SessionHostGpu::map_buffer`.
  - Verify `active_mapping_count() == 1`.
  - Call `shutdown_quiesce(false)` while `MappedRange` is still live; assert `drop_flag == false` (no UAF!).
  - Verify writing/reading through the live `MappedRange` works cleanly.
  - Pass a foreign `MappedRange` (wrong `HostToken`) to `unmap_buffer`; verify it is ignored and `active_mapping_count()` remains `1`.
  - Unmap the real `MappedRange`; assert `active_mapping_count() == 0` and `drop_flag == true`.

### 2. `nyxia-hle` (`exception_dispatch.rs`, `kernel.rs`, `loader.rs`, `modules.rs`)
- **Compile-time layout checks:** `Win64ContextPrefix`, `Win64RecoveryContext`, and `GuestJumpBuf` `const _: () = { assert!(offset_of!(...) == ...); };`.
- **Synthetic `dispatch_unhandled_exception_filter` tests (cross-platform where applicable, full `CONTEXT` on Windows x86-64):**
  - Default (recovery unarmed): returns exact existing dispositions for guest filter `-1`/`0`/`1`, cleared filter `0`, and unconfigured chaining.
  - Armed + host RIP: chains `previous_filter`, never triggers recovery.
  - Armed + `EXCEPTION_STACK_OVERFLOW`: returns `EXCEPTION_CONTINUE_SEARCH`, never triggers recovery.
  - Armed + `EXCEPTION_NONCONTINUABLE`: refuses recovery, does not return `-1` from recovery path.
  - Armed + guest filter returns `EXCEPTION_CONTINUE_EXECUTION` (`-1`): honors guest filter, `GUEST_FAULT_INFO` stays `None`.
  - Armed + guest filter returns `EXCEPTION_CONTINUE_SEARCH` (`0`) or `EXCEPTION_EXECUTE_HANDLER` (`1`): recovers, writes `rax = 1`, callee-saved regs, `rsp`, `rip`, `mxcsr`, `xmm6..15`, clears `TF`/`DF`, preserves `ContextFlags` and segment regs, returns `EXCEPTION_CONTINUE_EXECUTION` (`-1`).
  - Armed + guest filter cleared (`0`) or unconfigured: recovers and returns `-1`.
  - Armed + invalid/misaligned/read-only `ContextRecord` or missing `CONTEXT_CONTROL | CONTEXT_INTEGER` flags: fails safe without mutating `GUEST_FAULT_INFO`.
- **Nested `run_guest_entry` isolation test (x86-64):**
  - Outer `run_guest_entry_catching_faults` invokes inner `run_guest_entry`; verify `GUEST_FAULT_RECOVERY_ARMED` is `false` inside inner scope and restored to `true` after inner returns.
- **Live Win64 PE `INT 3` (`0xCC`) fault recovery + TLS balance test (`#[cfg(all(windows, target_arch = "x86_64"))]`, in `exception_dispatch.rs` `recovery_tests` for direct `pub(crate)` TLS inspection under `RECOVERY_TEST_LOCK`)**:
  - Load a synthetic PE whose entry point executes `0xCC` (`int 3`) under `HostExceptionDispatchGuard::install()` and `GuestStaticTlsGuard`.
  - Call `entry_image.call_entry_u64_catching_faults(base)`.
  - Assert outcome is `GuestEntryOutcome::Faulted { exception_code: EXCEPTION_BREAKPOINT, rip }` with `rip == entry_va`.
  - Assert `gs:[0x58]` equals `host_tls_ptr` and `frame.in_guest == 0` immediately after return!
  - Repeat with a synthetic PE that triggers an access violation (`mov eax, [0]`) and confirm `EXCEPTION_ACCESS_VIOLATION` recovery and TLS restoration.
- **`unload_without_detach` test:**
  - Load a synthetic DLL whose `DllMain(DLL_PROCESS_DETACH)` writes a sentinel to memory (or faults).
  - Call `ctx.unload_without_detach()`.
  - Assert sentinel was NOT written (detach callback never executed), `modules.loaded_count() == 0`, and `lookup_module_base_for_pc(base)` returns `None`.

### 3. `nyxia-app` (`boot_summary.rs`, `boot_cli.rs`, `tests/boot_probe_cli.rs`)
- **`boot_summary.rs`:**
  - Add `BootProbeStatus::Faulted` case to `summary_json_schema_statuses_and_key_order` and `rendering_normal_quiet_verbose_and_error` (confirming `"FAULTED"`, exact 14 sorted JSON keys, `exit_code: null`, quiet line `[nyxia-boot] stage=entry status=FAULTED ...`).
- **`boot_cli.rs`:**
  - **`boot_probe_entry_guest_int3_recovers_tears_down_host_writes_summary_and_dumps_first_frame` (`#[cfg(all(windows, target_arch = "x86_64"))]`):**
    - Build a synthetic `.szvd` containing a DLL (`DllMain` records attach/detach flag or faults on detach) and an EXE that imports `kernel32.dll!GetModuleHandleW` (populates `Recent HLE Calls`) and then executes `0xCC` (`int 3`).
    - Pre-seed a counting mock `SessionHostGpu` (or run through a helper wiring `SessionHostGpu` + `FirstFrameDumper` with a pre-published synthetic frame in `FrameSink`).
    - Assert:
      1. `run_boot_probe_cli` returns `Err(...)` (non-zero CLI exit semantics).
      2. Report contains `Status: FAULTED`, `EXCEPTION_BREAKPOINT` / `0x80000003`, `Recent HLE Calls:`, `Thread Summary:`, and `First Frame Dump: SAVED`.
      3. `--probe-summary-json` exists, parses as schema v1 with `status: "FAULTED"`, `exit_code: null`, `faults.guest_faults >= 1`, `faults.guest_breakpoints >= 1`, `frames_presented >= 1`, `first_frame_dumped: true`, and contains no host paths or raw addresses.
      4. `--dump-first-frame` PNG exists and is a valid PNG.
      5. `DllMain(DLL_PROCESS_DETACH)` was skipped.
      6. `SessionHostGpu` inner `HostGpu` had `wait_idle()` called once and was dropped (`dropped == true`).
  - Existing `boot_probe_entry_timeout_reports_bounded_status_thread_summary_and_recent_calls` continues to pass with `LAST_TIMEOUT_PHASE_MS` tightly bounded (confirming `shutdown_quiesce(false)` stays non-blocking).
- **`tests/boot_probe_cli.rs` (child-process test, `#[cfg(all(windows, target_arch = "x86_64"))]` optional or synthetic check):**
  - Confirm existing map/error/dump tests remain green with zero schema breakage.
