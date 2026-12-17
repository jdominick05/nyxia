# M8G Plan: GameCore XMem physical-page ABI, sync/resume diagnostics, boot-probe timeout hardening

- Issue: #121
- Branch: `fix/121-m8g-xmem-sync-diag`
- Base: `e91127d`
- Scope: `nyxia-hle` (GameCore XMem thunks, sync diagnostics, thread summary), `nyxia-app` (`--boot-probe` timeout report/teardown/stdout flush), synthetic tests.
- Clean-room: no title/archive names, machine or ROM paths, session IDs, or raw live logs appear in this plan, tests, code, or PR text. All fixtures are hand-built synthetic PE32+ images and synthetic handles. Public Win32/GDK API names already in the repo are used as-is.

> **Revision note (PR #122 follow-up review):** The public Xbox XMem contract confirms that `XMemMapPhysicalPages` with a NULL `PageArray` **decommits/unmaps** `[VirtualAddress, VirtualAddress + NumberOfPages * 64 KiB)` while preserving the reservation, and that `XMemMapPhysicalPagesScatter` with a NULL `PageArray` unmaps every listed VA while a zero PFN in a non-NULL parallel `PageArray` unmaps that VA (a nonzero PFN maps/commits it). Non-NULL Map/Scatter entries unmap any existing mapped pages first, then commit. `XMemFreePhysicalPages` returns FALSE (`0`) when fewer than the requested IDs are freed (known IDs are still freed). Sections 1.2, 5.1, 6.1–6.3 reflect this corrected contract; earlier wording below that treated NULL `page_numbers` as "allowed = commit" is superseded. The boot-probe timeout E2E synthetic blocking PE also uses a unique high 64 KiB-aligned ImageBase so its intentionally leaked mapping cannot collide with the default ImageBase in later tests of the same binary. A further CI follow-up narrows the slow-wait trace predicate: an immediate zero-timeout poll (`timeout_ms == 0`) that returns `WAIT_TIMEOUT`/false without blocking (or a fast signaled wait) emits no line, preventing tight poll loops from adding trace noise or displacing other tests' ring entries; failures and waits of at least 100 ms still log even with `timeout_ms == 0`. The boot-probe timeout E2E uses a generous finite 20 s outer elapsed bound solely because software Vulkan (lavapipe) initialization can take several seconds on CI, and separately guards timeout latency via a test-only `LAST_TIMEOUT_PHASE_MS` measurement captured immediately before `recv_timeout` and stored at the end of the Timeout arm (asserted `200 <= phase_ms < 2000`).

---

## 1. Root-cause confirmation and corrected XMem ABI

### 1.1 Confirmed root cause at `e91127d`

`crates/nyxia-hle/src/gamecore.rs` (`win64_xmem_allocate_physical_pages`, lines ~803-834) implements a four-argument contract `(flags: u64, num_pages: usize, page_size: usize, page_numbers: *mut usize) -> HRESULT`. The live Win64 call site uses the three-argument GameCore contract:

```
XMemAllocatePhysicalPages(flags in RCX, num_pages_ptr in RDX, page_numbers_ptr in R8) -> BOOL
```

Consequences at the live call site:

1. `num_pages` receives the **guest pointer to the u64 page count** as if it were a count, so the loop bound is a huge pointer-sized value.
2. `page_size` receives the **guest output-buffer pointer** from R8.
3. `page_numbers` receives whatever stale value was left in R9 (the fourth register) and `*page_numbers.add(i) = id` writes through that stale pointer, producing the host ACCESS_VIOLATION (`0xC0000005`) inside `win64_xmem_allocate_physical_pages`.
4. The function returns `S_OK` (`0`) where the guest expects a nonzero BOOL; even if the loop were reached, the guest would treat the call as failure.
5. The trace line is emitted only after the loop (`gamecore.rs:828-832`), so no `XMemAllocatePhysicalPages` line is ever reached; the worker thread dies before the main thread can return a timeout report.

The other XMem exports have adjacent latent mismatches (all in `gamecore.rs:836-1141`):

- `XMemFreePhysicalPages`: takes `*const usize` element width instead of `u64` IDs and returns HRESULT `S_OK` instead of BOOL.
- `XMemMapPhysicalPages`: five-arg `(va, num_pages, page_size, flags, page_numbers)` instead of three-arg `(va, num_pages, page_numbers)`, rejects NULL `page_numbers` (corrected contract: NULL `page_numbers` decommits/unmaps the range while preserving the reservation), and **falls back to returning `virtual_address` when commit fails**, fabricating success.
- `XMemMapPhysicalPagesScatter`: same wrong five-arg shape, rejects NULL `page_numbers` (corrected contract: NULL `page_numbers` unmaps every listed VA; zero PFN entries in a non-NULL parallel array unmap that VA), does not commit inside tracked reservations, returns HRESULT.
- `XMemGetWorkingSetStatistics`: one-arg `(stats_ptr)` so flags (observed `0x2000000A`, `0x20000001`) in RCX are written through as a pointer (host fault); returns `S_OK`; the 48-byte struct stops before the guest-read u32 offsets `0x48`/`0x4C`; the guest zeroes a buffer of at least `0x78` bytes.
- `XMemIsToolsMemAvailable`: returns `0`; guest asserts nonzero.
- `XMemTransferMemory`: implemented as a three-pointer memcpy `(dst, src, size)` returning HRESULT; the live contract is `(flags in ECX, size in RDX) -> BOOL`, so the old code would dereference the flags value `1` as a destination pointer.

`XMemVirtualAlloc` / `XMemVirtualQuery` / `XMemAlloc` / `XMemFree` already matched the live entry calls and stay functionally unchanged.

### 1.2 Corrected ABI table

All thunks are `unsafe extern "win64" fn(...)`. Win64 integer args arrive in RCX, RDX, R8, R9; `BOOL` returns 1 (`TRUE`) or 0 (`FALSE`) in EAX (zero-extended to RAX by the `i32` return); pointer returns are full 64-bit RAX. Page-number elements and all page IDs are **`u64`** across every export. Default page size is fixed at **64 KiB (`0x10000`)**; no export takes a page-size argument.

`XMemState` tracking updates: `physical_pages: HashMap<u64, usize>` maps page ID -> 65_536 bytes; `next_page_id: u64` starts at 1 and advances with `checked_add`; `mappings: HashMap<usize, usize>` maps tracked VA -> committed byte length; `allocs`, `allocated_virtual_bytes`, `allocated_physical_bytes`, `peak_allocated_bytes` keep saturating arithmetic and `update_peak()`.

Defensive bound: `const XMEM_MAX_PAGES_PER_CALL: u64 = 262_144;` (= 16 GiB reported total physical memory / 64 KiB). Any count above this (including pointer-sized values) is refused with the failure return before any loop, state mutation, or guest-memory write.

| Export | Rust thunk signature (`extern "win64"`) | Registers | Return | Validation / refusal (no host fault, no panic) | Semantics / tracking | Capped trace line (category `Xmem`, after result) |
|---|---|---|---|---|---|---|
| `XMemAllocatePhysicalPages` | `(flags: u32, num_pages: *mut u64, page_numbers: *mut u64) -> i32` | flags RCX, `num_pages` RDX, `page_numbers` R8 | BOOL `1`/`0` | Return `0` if `num_pages.is_null()` or `page_numbers.is_null()`; read `count = *num_pages` only after non-null; refuse `count == 0`, `count > XMEM_MAX_PAGES_PER_CALL`, or `count.checked_mul(64 KiB)` overflow. On refusal leave `*num_pages` and the output buffer untouched (validate before any write). Any `flags` value is accepted (observed `0x180`/`0x280`/`0x380`; flags do not encode page size). | Allocate `count` distinct nonzero IDs from `next_page_id` with overflow check; insert each as 64 KiB in `physical_pages`; add `count * 65_536` to `allocated_physical_bytes` (saturating); `update_peak()`; drop `XMEM_STATE` guard; write IDs as `u64` to `page_numbers[0..count]`; write back `*num_pages = count` (in/out count preserved) on success. | `XMemAllocatePhysicalPages(flags={flags:#x}, num_pages_ptr={:#x}, page_numbers={:#x}, count={count}) -> 1`; failures: `... -> 0` (optional `(reason)` suffix, e.g. `(null_num_pages)`, `(invalid_count)`). One line per call regardless of `count`. |
| `XMemFreePhysicalPages` | `(num_pages: usize, page_numbers: *const u64) -> i32` | count RCX, `page_numbers` RDX | BOOL `1`/`0` | `num_pages == 0` -> `1` no-op (NULL allowed); `num_pages > 0 && page_numbers.is_null()` -> `0`; `num_pages > XMEM_MAX_PAGES_PER_CALL as usize` -> `0`. Known IDs are freed; unknown IDs are ignored; returns `1` only when all `num_pages` requested IDs were actually freed, otherwise `0`. | Collect/iterate IDs; remove known IDs, subtract their stored size (64 KiB) from `allocated_physical_bytes` with `saturating_sub`; count successful removals and return `freed_count == num_pages`. Do not hold `XMEM_STATE` across guest reads (copy IDs into a local `Vec<u64>` first). | `XMemFreePhysicalPages(num_pages={num_pages}, page_numbers={:#x}) -> 1` / `-> 0`. |
| `XMemMapPhysicalPages` | `(virtual_address: *mut c_void, num_pages: usize, page_numbers: *const u64) -> *mut c_void` | va RCX, count RDX, `page_numbers` R8 | mapped/unmapped VA or NULL | Return NULL if `virtual_address` is NULL, `num_pages == 0`, `num_pages > XMEM_MAX_PAGES_PER_CALL as usize`, byte-size multiplication/VA-end overflows, or no active `KernelContext::current()`. Require `[va, va + total)` inside a tracked reservation via `ctx.virtual_free(va, total, MEM_DECOMMIT)`; decommit/commit failure -> NULL (never return `va` on failure). `page_numbers` NULL means unmap/decommit; non-NULL means unmap any existing mapped pages then commit (PageArray contents are not dereferenced/validated). | `total = num_pages * 65_536`. NULL PageArray: call `ctx.virtual_free(va, total, MEM_DECOMMIT)`; on success remove/adjust tracked `mappings` overlapping `[va, va + total)` and return `va`. Non-NULL PageArray: decommit existing range, call `ctx.virtual_alloc(va, total, MEM_COMMIT, PAGE_READWRITE)` before locking `XMEM_STATE`; if 0 -> record unmapping and return NULL; on success update tracked mappings (remove overlap, insert `mapped -> total`, equals `va` for page-aligned reservations) and return `mapped`. | `XMemMapPhysicalPages(va={va:#x}, num_pages={num_pages}, page_numbers={ptr:#x}) -> {mapped:#x}` (`0x0` on failure; NULL PageArray success returns `va`). |
| `XMemMapPhysicalPagesScatter` | `(virtual_addresses: *const *mut c_void, num_pages: usize, page_numbers: *const u64) -> i32` | vas RCX, count RDX, `page_numbers` R8 | BOOL `1`/`0` | Return `0` if `virtual_addresses.is_null()`, `num_pages == 0`, `num_pages > XMEM_MAX_PAGES_PER_CALL as usize`, or no active `KernelContext`. Each `virtual_addresses[i]` must be non-null and inside a tracked reservation; a null entry or failed decommit/commit returns `0`. NULL `page_numbers` unmaps/decommits every listed VA; non-NULL `page_numbers` is a parallel array where PFN `0` unmaps that VA and a nonzero PFN unmaps any existing page then maps/commits that VA. Earlier successful entries remain applied to kernel and tracked state on a later failure (no rollback; mapping ops for all successful entries are applied before returning `0`). | Read VA entries and optional PFN entries into local `Vec`s (do not hold `XMEM_STATE` across guest reads); for each VA call `ctx.virtual_free(va, 65_536, MEM_DECOMMIT)` (and for nonzero PFN then `ctx.virtual_alloc(va, 65_536, MEM_COMMIT, PAGE_READWRITE)`); record ordered unmap/map ops; apply them to `mappings` on success and on partial failure (remove range splits/removes tracked segments; map inserts `mapped -> 65_536`). | `XMemMapPhysicalPagesScatter(vas={:#x}, num_pages={num_pages}, page_numbers={ptr:#x}) -> 1` / `-> 0`. |
| `XMemGetWorkingSetStatistics` | `(flags: u32, stats: *mut XMemWorkingSetStatistics) -> i32` | flags ECX, stats RDX | BOOL `1`/`0` | `stats.is_null()` -> `0`; no other flag refusal (accept `0x2000000A`, `0x20000001`, and any other value). | Lock `XMEM_STATE` only to read counts, drop guard, then write the full **0x78-byte** struct: `total_physical_bytes = 16 GiB`, `allocated_physical_bytes`, `allocated_virtual_bytes`, `peak_allocated_bytes`, `active_physical_pages = physical_pages.len() as u64`, `active_mappings = mappings.len() as u64`, reserved words `0`. Return `1`. | `XMemGetWorkingSetStatistics(flags={flags:#x}, stats={:#x}) -> 1` / `-> 0`. |
| `XMemIsToolsMemAvailable` | `() -> i32` | — | BOOL `1` | Never fails. | Return `1` (guest asserts nonzero). | `XMemIsToolsMemAvailable() -> 1`. |
| `XMemTransferMemory` | `(flags: u32, size: usize) -> i32` | flags RCX, size RDX | BOOL `1` | Never dereferences `flags` or `size`; no pointer arguments. Accept any `flags`/`size` including `flags = 1`, `size = 0`. | No host copy is required for the HLE surface; acknowledged as a successful tool-memory transfer request. Return `1`. | `XMemTransferMemory(flags={flags:#x}, size={size}) -> 1`. |

Registration table in `register_gamecore_exports` (`gamecore.rs:1638-1683`, 13 names) is unchanged in names and module (`"xmem"`); only thunk signatures/bodies change, so `ExportRegistry` resolution is untouched.

### 1.3 Clean-room `XMemWorkingSetStatistics` layout (`#[repr(C)]`, 0x78 bytes)

Keep the existing six public fields and names for test compatibility, and add explicit reserved fields so every observed read offset is inside the struct and deterministically zero:

| Offset | Field | Type | Value written |
|---|---|---|---|
| `0x00` | `total_physical_bytes` | `u64` | `16 * 1024 * 1024 * 1024` (16 GiB) |
| `0x08` | `allocated_physical_bytes` | `u64` | tracked allocated physical bytes |
| `0x10` | `allocated_virtual_bytes` | `u64` | tracked allocated virtual/heap bytes |
| `0x18` | `peak_allocated_bytes` | `u64` | tracked peak |
| `0x20` | `active_physical_pages` | `u64` | `physical_pages.len()` |
| `0x28` | `active_mappings` | `u64` | `mappings.len()` |
| `0x30` | `reserved_30` | `[u64; 3]` (`0x30..0x48`) | `[0; 3]` |
| `0x48` | `reserved_48` | `u32` | `0` (stable across calls) |
| `0x4C` | `reserved_4c` | `u32` | `0` (stable across calls) |
| `0x50` | `reserved_50` | `[u64; 5]` (`0x50..0x78`) | `[0; 5]` |

The full struct is written in one assignment so any bytes the guest pre-zeroed in `0x00..0x78` are deterministically overwritten with the values above. Document each public field with a `///` comment (rustdoc `-D warnings`).

### 1.4 XMem tracing rule

Every XMem thunk emits at most one concise line **after** computing its result, and only when `crate::trace::should_trace_capped(HleTraceCategory::Xmem)` is true (that helper returns false without consuming budget when `hle_trace_stderr_enabled()` is false). `clear_hle_trace()` resets the `Xmem` counter. No per-page or per-element logging loops.

---

## 2. Targeted sync diagnostics (strictly gated by `hle_trace_stderr_enabled()`)

### 2.1 Trace categories and bounded budgets (`crates/nyxia-hle/src/trace.rs`)

Add a category-based cap while keeping existing APIs and constants intact:

```rust
/// Independent capped-trace category.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HleTraceCategory {
    HighFrequency, // existing should_trace_capped_hle_call() (TlsSetValue etc.)
    SlowWait,
    ThreadResume,
    ProcessExit,
    Exception,
    Xmem,
}

pub const HLE_CAPPED_TRACE_LIMIT: usize = 32;          // existing, HighFrequency
pub const HLE_SLOW_WAIT_TRACE_LIMIT: usize = 32;
pub const HLE_THREAD_RESUME_TRACE_LIMIT: usize = 32;
pub const HLE_PROCESS_EXIT_TRACE_LIMIT: usize = 16;
pub const HLE_EXCEPTION_TRACE_LIMIT: usize = 16;
pub const HLE_XMEM_TRACE_LIMIT: usize = 32;

pub fn should_trace_capped(category: HleTraceCategory) -> bool;
```

Implementation invariants:

- Counters are one `[AtomicUsize; 6]` static; index by category `as usize`.
- `should_trace_capped` first checks `hle_trace_stderr_enabled()`; when disabled it returns `false` immediately **without** incrementing any counter (zero-overhead when tracing is off).
- When enabled, CAS-loop against the category's limit, incrementing once and returning `true` while `< limit`, then `false`.
- `should_trace_capped_hle_call()` delegates to `HleTraceCategory::HighFrequency` so existing callers/tests behave identically.
- `clear_hle_trace()` resets the ring and all six counters (including the existing HighFrequency budget).
- `record_hle_call`, `recent_hle_calls`, `set_hle_trace_stderr`, `HLE_TRACE_CAPACITY = 256` keep their current behavior and poison-tolerant ring locking (`unwrap_or_else(|e| e.into_inner())`).
- Callers gate with `if crate::trace::should_trace_capped(HleTraceCategory::SlowWait) { crate::trace::record_hle_call(format!(...)); }` (category helper already checks the stderr-enabled flag; do not call `record_hle_call` at all when gated off).

### 2.2 Slow-wait probe in `kernel.rs`

Add a small private helper used by all five wait methods; it must not allocate or call `Instant::now()` when tracing is off:

```rust
const SLOW_WAIT_THRESHOLD_US: u128 = 100_000; // 100 ms

struct WaitTraceProbe {
    started: Option<Instant>,
}
impl WaitTraceProbe {
    fn start() -> Self {
        Self { started: crate::trace::hle_trace_stderr_enabled().then(Instant::now) }
    }
    fn finish(&self) -> Option<u128> {
        self.started.map(|s| s.elapsed().as_micros())
    }
}
```

Log predicate: `let waited_us = probe.finish();` log only if `waited_us` is `Some(waited)` and `(waited >= SLOW_WAIT_THRESHOLD_US || (timed_out && timeout_ms != 0) || failed)`. Immediate successful waits, immediate mismatches, and immediate zero-timeout polls that do not block (`timeout_ms == 0`, timed out without blocking) produce no line; failures always log even with `timeout_ms == 0`, and a wait that blocked for at least 100 ms logs regardless of `timeout_ms` (including `INFINITE`). Nonzero-timeout timeouts and failures remain bounded by the category cap (32); once exhausted, no formatting or ring lock occurs. `wait_for_single_object`, `wait_for_multiple_objects`, `sleep_condition_variable_cs`, `sleep_condition_variable_srw`, and `wait_on_address` are instrumented in their `KernelContext` methods (so thunks such as `win64_wait_for_single_object_ex` and `threadpool.rs` slice waits are covered). Because the probe is taken at method entry before acquiring any waitable and `finish()`/`record_hle_call` run after the wait returns, neither the ring mutex nor any guest-visible lock (`HandleTable`, handle table entries, `suspend_count`, SRW/CS/CV internals, `AddressWaitTable`) is held during a blocking wait.

Exact formats (all include waited microseconds, timeout, handle/address, result):

- `WaitForSingleObject(h={handle:#x}, timeout_ms={timeout_ms}) -> result={result:#x} (waited_us={waited})` — failure: invalid handle yields `result=0xffffffff` (`WAIT_FAILED`), logged as failed even if immediate.
- `WaitForMultipleObjects(count={n}, wait_all={wait_all}, timeout_ms={timeout_ms}) -> result={result:#x} (waited_us={waited})` — when a first handle is available append `h0={h0:#x}` after `wait_all=...`; immediate invalid args (`count == 0`, `count > MAXIMUM_WAIT_OBJECTS`, null `lp_handles`, invalid handle) log `result=0xffffffff` with `waited_us=0`.
- `SleepConditionVariableCS(cv={cv:#x}, cs={cs:#x}, timeout_ms={timeout_ms}) -> result={i32::from(ok)} (waited_us={waited})` — timed-out wait (`false`) and null cv/cs failure log; woken fast path does not.
- `SleepConditionVariableSRW(cv={cv:#x}, srw={srw:#x}, timeout_ms={timeout_ms}, flags={flags:#x}) -> result={i32::from(ok)} (waited_us={waited})` — same rule.
- `WaitOnAddress(addr={addr:#x}, size={address_size}, timeout_ms={timeout_ms}) -> result={i32::from(ok)} (waited_us={waited})` — timed-out wait and invalid args/error log; immediate value-mismatch (`Signaled`, fast) does not.

### 2.3 `ResumeThread` trace (`kernel.rs::resume_thread`)

After the existing lookup and after the `suspend_count` mutex guard is dropped (capture `prev` first, then release the guard), emit under `HleTraceCategory::ThreadResume`:

- Success (valid handle, any previous count): `ResumeThread(h={handle:#x}) -> prev_suspend={prev}` (for a `CREATE_SUSPENDED` thread resumed once, `prev_suspend=1`).
- Failure (`get_thread` returns invalid handle; existing return `u32::MAX`, `ERROR_INVALID_HANDLE`): `ResumeThread(h={handle:#x}) -> FAILED (prev_suspend=0xffffffff)`.

No trace call is made while holding `th.suspend_count`.

### 2.4 `ExitProcess`, `TerminateProcess`, `RaiseException` (capped, gated)

Thunks exist in the repo:

- `kernel.rs::abi::win64_exit_process` (currently calls `record_hle_call` unconditionally at line ~4199).
- `kernel.rs::abi::win64_terminate_process` (line ~4888) delegates to `win64_exit_process`, which mislabels its line as `ExitProcess`; factor a shared internal exit helper taking a trace label: `win64_exit_process` traces `ExitProcess(code={u_exit_code})`, `win64_terminate_process` traces `TerminateProcess(code={u_exit_code})` (no duplicate/mislabeled `ExitProcess` line), both under `HleTraceCategory::ProcessExit` and both preserve current exit-code/landing-pad behavior.
- `win32_extra.rs::win64_raise_exception` (line ~1404) currently calls `record_hle_call` unconditionally: replace with gated capped `HleTraceCategory::Exception` line `RaiseException(code={dw_exception_code:#x}, flags={dw_exception_flags:#x}, argc={n_number_of_arguments})`.
- `win32_extra.rs::win64_raise_fail_fast_exception` (line ~1458): optional but recommended first-class gated capped line under `Exception`: `RaiseFailFastException(flags={dw_flags:#x})`; thunk still returns without aborting the host.

All three are strictly gated: when `hle_trace_stderr_enabled()` is false they add nothing to the ring. Budgets are shared within each category (`ProcessExit` 16, `Exception` 16) and reset by `clear_hle_trace()`.

---

## 3. Boot-probe timeout/teardown design

### 3.1 Lock-safe thread summary (`crates/nyxia-hle/src/handles.rs`)

Add to `HandleTable`:

- Field `threads_created: AtomicU64` initialized to `0` in `new()`; incremented with `fetch_add(1, Ordering::Relaxed)` inside `insert_thread` (counts every successfully registered guest `CreateThread` handle, even after the handle is closed; failed spawns before `insert_thread` are not counted).
- Public struct and constant:

```rust
/// Maximum number of pending thread handle values included in a [`ThreadSummary`].
pub const THREAD_SUMMARY_PENDING_HANDLE_LIMIT: usize = 16;

/// Non-blocking snapshot of guest thread handles in a [`HandleTable`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ThreadSummary {
    /// Total guest threads registered via `CreateThread` (monotonic atomic counter).
    pub created: u64,
    /// Open handle entries whose object is `HandleObject::Thread`.
    pub open_thread_handles: usize,
    /// Open, not finished, suspend count == 0.
    pub running: usize,
    /// Open, not finished, suspend count > 0.
    pub suspended: usize,
    /// Open and finished (`finished == true`).
    pub exited: usize,
    /// Open, not finished, suspend-count mutex contended (state not read).
    pub unknown: usize,
    /// True when `HandleTable`'s own mutex `try_lock` failed; all counts except
    /// `created` are then placeholders (zero) and `pending_handles` is empty.
    pub table_contended: bool,
    /// Up to `THREAD_SUMMARY_PENDING_HANDLE_LIMIT` open thread handle raw ids, sorted ascending.
    pub pending_handles: Vec<u64>,
}
```

`pub fn try_thread_summary(&self) -> ThreadSummary`:

- Read `created = self.threads_created.load(Ordering::Relaxed)` first (never blocks).
- `match self.inner.try_lock()`:
  - `Ok(guard)` -> iterate entries; on `HandleObject::Thread(th)` increment `open_thread_handles`, push raw handle into `pending_handles` while `len() < THREAD_SUMMARY_PENDING_HANDLE_LIMIT`; read `th.is_finished()` (atomic) and `th.suspend_count.try_lock()`:
    - `Ok(g)` -> `*g`
    - `Err(TryLockError::Poisoned(p))` -> `*p.into_inner()`
    - `Err(TryLockError::WouldBlock)` -> `unknown += 1; continue` (not classified running/suspended/exited)
    - then `finished` -> `exited += 1`, else `count > 0` -> `suspended += 1`, else `running += 1`.
  - `Err(TryLockError::Poisoned(guard))` -> proceed exactly as `Ok(guard)` (repo poison-recovery pattern).
  - `Err(TryLockError::WouldBlock)` -> return `ThreadSummary { created, table_contended: true, ..Default::default() }` immediately (never blocks, never waits on a running guest worker holding the table).
- `pending_handles.sort_unstable()` before returning for deterministic report ordering (`HashMap` iteration is unordered).
- Do not touch `join_handle` mutex or join any thread.
- `KernelContext::handles()` already returns `&HandleTable`; no new `KernelContext` fields/methods are needed.

### 3.2 Timeout branch in `crates/nyxia-app/src/boot_cli.rs` (`BootStage::Entry`)

Current timeout arm (`boot_cli.rs:459-471`) writes `Status: TIMEOUT after {timeout_ms} ms` into `out`, then calls `drop(_d3d_guard)` before `drop(_kernel_guard)` and `std::mem::forget(ctx)`. `D3D12RuntimeGuard::drop` (`crates/nyxia-d3d12/src/exports.rs:51-61`) locks the process-global `PROCESS_CONTEXTS: Mutex<Vec<...>>`; a contended/leaked lock held by guest/host worker state can block teardown before the report is returned. Recent HLE calls are also only appended after the match when `trace_hle` is true (`boot_cli.rs:486-488`), and `main.rs` prints without an explicit flush.

New timeout arm behavior, in order:

1. `meta_rx.try_recv()` prints `Entry Point VA`/`Registered .pdata Entries` if available (existing).
2. `writeln!(out, "Status: TIMEOUT after {timeout_ms} ms")` — exact existing status string, unchanged for compatibility.
3. `append_thread_summary(&mut out, &ctx.handles().try_thread_summary());` — computed **before** `std::mem::forget(ctx)`; uses only `try_lock`/atomics and cannot hang. Formatting:

```
Thread Summary: created={created} running={running} suspended={suspended} exited={exited} open_thread_handles={open} unknown={unknown} table_contended={true|false}
Pending Thread Handles: (none)
```

or, when handles exist and table was not contended:

```
Pending Thread Handles: 0x100, 0x104 (+{extra} more)
```

with `extra = open_thread_handles.saturating_sub(pending_handles.len())`; if `table_contended` print `Pending Thread Handles: (unavailable)`. Note: the boot-probe entry worker is a host harness thread, not a guest `CreateThread` handle, so an entry PE that never calls `CreateThread` legitimately reports `created=0 running=0 suspended=0 exited=0 open_thread_handles=0 unknown=0 table_contended=false`.
4. `append_recent_hle_calls(&mut out);` unconditionally on timeout (32 most recent entries from the ring, `(none)` if empty), and set `recent_calls_appended = true` so the post-match `if trace_hle && ...` block does not append a duplicate.
5. Non-blocking teardown:
   - Remove `drop(_d3d_guard)`; call `std::mem::forget(_d3d_guard);` so `D3D12RuntimeGuard::drop` / `PROCESS_CONTEXTS.lock()` is never executed on the timeout path (the leaked `Arc<D3D12RuntimeContext>` and guard entry are harmless because the CLI process exits immediately after reporting; in in-process tests the leaked context remains valid for the process lifetime).
   - Keep `drop(_kernel_guard)` (pure thread-local `ACTIVE_KERNEL` pop, no locks) or forget it; keep `std::mem::forget(ctx)` exactly as today (leaks guest-mapped modules/allocations so the detached worker never observes unmapped code; skips `KernelContext::drop` / `modules.detach_all` / memory free).
   - Do **not** `join()` the worker `JoinHandle` (drop detaches it, as today).
   - `DiagnosticVehGuard::drop` only calls `RemoveVectoredExceptionHandler`; it may stay as-is (optional `std::mem::forget(_veh)` on Windows if absolute zero teardown calls are desired; not required).
   - No other guard/local touched on this path acquires a guest-shared or process-global mutex: `HleTraceStderrGuard::drop` is an atomic store, mpsc receivers/senders drop without blocking, `String`/`Vec` drops are local.
6. Keep the `Disconnected` branch behavior unchanged.

At the end of `run_boot_probe`, replace the trace append condition with `if trace_hle && !recent_calls_appended && matches!(stage, BootStage::Init | BootStage::Entry) { append_recent_hle_calls(&mut out); }`. `append_recent_hle_calls` already uses `nyxia_hle::recent_hle_calls(32)` directly (no `KernelContext` needed). `append_thread_summary(out: &mut String, summary: &nyxia_hle::handles::ThreadSummary)` is a private helper in `boot_cli.rs`, unit-testable with a hand-built `ThreadSummary`.

### 3.3 Explicit stdout flush (`crates/nyxia-app/src/main.rs`)

Add a small helper and use it for the boot-probe report path:

```rust
fn write_report_and_flush<W: std::io::Write>(mut out: W, report: &str) -> std::io::Result<()> {
    out.write_all(report.as_bytes())?;
    out.flush()
}
```

In the `if let Some(path) = cli.boot_probe` branch replace `print!("{report}");` with:

```rust
let stdout = std::io::stdout();
let mut lock = stdout.lock();
write_report_and_flush(&mut lock, &report)?;
```

Writing/reporting errors propagate as `anyhow::Error` via `?`. This guarantees the full timeout report (status, thread summary, recent HLE calls) is written and flushed to stdout before `main` returns and the host process exits, independent of line buffering.

---

## 4. Exact file-touch matrix

### Created

| File | Contents |
|---|---|
| `designs/m8g-xmem-sync-diag-plan.md` | This plan (planner-written; author does not rewrite). |
| `crates/nyxia-hle/tests/sync_diag_tests.rs` | New integration tests: slow-wait gating/threshold/format/cap, ResumeThread trace, ExitProcess/TerminateProcess/RaiseException cap/gating, XMem trace single-line/gating/cap, ring-mutex-not-held-during-wait, thread summary counts and try-lock safety. File-local `static TRACE_LOCK: Mutex<()>` + `TraceGuard` serialize all global-trace tests. |

### Modified

| File | Changes |
|---|---|
| `crates/nyxia-hle/src/gamecore.rs` | XMem section only: rewrite the 7 thunk signatures/bodies per section 1.2; update `XMemWorkingSetStatistics` to 0x78-byte layout per section 1.3; change `XMemState` page-id keys/width to `u64` (`physical_pages: HashMap<u64, usize>`, `next_page_id: u64`); add `XMEM_MAX_PAGES_PER_CALL`; add `HleTraceCategory::Xmem` capped single-line traces per 1.4. Leave `XMemAlloc`/`XMemFree`/`XMemVirtualAlloc`/`XMemVirtualQuery` logic and `register_gamecore_exports` names intact. |
| `crates/nyxia-hle/src/trace.rs` | Add `HleTraceCategory`, per-category limits, `[AtomicUsize; 6]` counters, `should_trace_capped`; route `should_trace_capped_hle_call` through `HighFrequency`; reset all counters in `clear_hle_trace`; add unit tests for category cap/gating/independence/reset (all tests hold a file-local `TEST_LOCK`, including the existing cap test). |
| `crates/nyxia-hle/src/handles.rs` | Add `threads_created: AtomicU64` to `HandleTable` (increment in `insert_thread`); add `THREAD_SUMMARY_PENDING_HANDLE_LIMIT`, `ThreadSummary`, `HandleTable::try_thread_summary` (try_lock + atomics + sorted capped pending handles + contended/poison handling); add `#[cfg(test)]` unit test proving `try_thread_summary` returns `table_contended=true` without blocking when `inner` is locked by the test thread, and that `created` is still reported. |
| `crates/nyxia-hle/src/kernel.rs` | Add `WaitTraceProbe` + slow-wait trace emission in `wait_for_single_object`, `wait_for_multiple_objects`, `sleep_condition_variable_cs`, `sleep_condition_variable_srw`, `wait_on_address`; emit gated capped `ResumeThread` trace in `resume_thread` after dropping `suspend_count` guard; emit gated capped `ExitProcess`/`TerminateProcess` traces via shared exit helper (no unconditional `record_hle_call` in exit path). No change to `create_thread` semantics or its existing trace line, wait primitives, or `Drop`. |
| `crates/nyxia-hle/src/win32_extra.rs` | Replace unconditional `record_hle_call` in `win64_raise_exception` with gated capped `HleTraceCategory::Exception` trace; optional gated capped `RaiseFailFastException` line. No functional change to VEH dispatch. |
| `crates/nyxia-hle/tests/ucrt_and_gamecore_tests.rs` | Update the two existing XMem test call sites to the new ABI/BOOL returns/2-arg stats/3-arg map/`u64` page arrays; add new comprehensive XMem tests (layout offsets/size 0x78, refusal cases, count in/out writeback, null non-NULL PageArray commit, NULL PageArray unmap/decommit and zero-PFN Scatter unmap, BOOL 1/0, overflow/huge-count refusal, partial-free false return, partial-scatter consistency, transfer no-deref). |
| `crates/nyxia-app/src/boot_cli.rs` | Timeout arm: `Status: TIMEOUT` line, `append_thread_summary` before forget, unconditional recent HLE calls on timeout (no duplicate), replace `drop(_d3d_guard)` with `std::mem::forget(_d3d_guard)`, keep `forget(ctx)` and detached handle; add `recent_calls_appended` flag; add `append_thread_summary` helper; add E2E synthetic blocking-PE timeout test (and helper unit test for summary formatting if useful). |
| `crates/nyxia-app/src/main.rs` | Add `write_report_and_flush` helper; use it (locked stdout + explicit `flush`) in the `--boot-probe` branch; add unit test with a flush-tracking mock writer verifying `write_all` then `flush` ordering. |

### Explicitly untouched (lane disjointness / scope guard)

| Path | Why untouched |
|---|---|
| `crates/nyxia-hle/src/lib.rs` | Thin entry module: no bulk logic added; new public items remain under existing `trace`, `handles`, `kernel`, `gamecore`, `win32_extra` modules (tests/boot_cli use module paths such as `nyxia_hle::handles::ThreadSummary`); existing re-exports stay unchanged. |
| `crates/nyxia-hle/src/ucrt/mod.rs` and any `mod.rs` | Thin entry modules. |
| `crates/nyxia-hle/src/dstorage.rs`, `gdk.rs`, `modules.rs`, `exports.rs`, `loader.rs`, `tls.rs`, `tls_bridge.rs`, `threadpool.rs`, `user32.rs`, `winhttp.rs`, `winrt.rs`, `winsock.rs`, `xaudio2.rs`, `media.rs`, `heap.rs`, `audio_dsp.rs`, `audit.rs`, `etw_crypt.rs`, `pe.rs`, `seh.rs`, `error.rs` | No changes required; threadpool slice waits are covered via `KernelContext` instrumentation. |
| `crates/nyxia-d3d12/**` (including `src/exports.rs`) | `PROCESS_CONTEXTS` / `D3D12RuntimeGuard::drop` left unchanged; timeout path avoids calling it via `mem::forget`. No D3D12 device work (out of scope). |
| `crates/nyxia-os/**` (including `src/sync.rs`) | `wait_multiple` / `AddressWaitTable` / clock primitives already expose timeout results needed for wait tracing; no trait changes. |
| `crates/nyxia-vfs/**`, `crates/nyxia-pack/**` | Unrelated. |
| Other existing test files: `crates/nyxia-hle/tests/{api_set_and_audit_tests,dstorage_x_tests,gdk_tests,guest_pe_e2e,live_boot_tests,net_media_dsp_tests,overlapped_io_tests,pe_and_kernel_tests,recursive_loader_tests,ucrt_tail_tests,win32_application_loop,win32_tail_tests}.rs` | Existing tests stay as-is; new sync/trace tests live in the new `sync_diag_tests.rs` file to keep diffs disjoint. |
| Other `crates/nyxia-app/src/**` (`runtime.rs`, `ui.rs`, `bench.rs`, `smoke.rs`, `demo3d.rs`, etc.) | Unrelated CLIs/GUI; only `boot_cli.rs` and `main.rs` boot-probe path change. |
| `Cargo.toml`, `Cargo.lock`, `THIRD_PARTY.md` | No new dependencies or workspace changes. |
| `docs/**`, `README.md`, `AGENTS.md`, `.github/**`, `tools/**` | No documentation/CI/tool changes required; the plan lives under `designs/`. |

Implementation order recommendation: `gamecore.rs` ABI + `ucrt_and_gamecore_tests.rs`; `trace.rs`; `handles.rs` + `kernel.rs` + `win32_extra.rs` + new `sync_diag_tests.rs`; `boot_cli.rs` + `main.rs`; then full gates and live scratch probe.

---

## 5. Synthetic test plan (clean-room, deterministic, cross-platform)

All tests use only synthetic PE32+ images, synthetic handles/pointers, and the existing `TempDir`/`LooseDirVfs`/`default_memory`/`default_clock` patterns. No title assets, no GPU, no network. Where tests directly invoke `extern "win64"` thunks or map synthetic Win64 entry code, gate with `#[cfg(target_arch = "x86_64")]` (both Windows and Linux x86-64 CI run them; non-x86-64 builds skip those cases cleanly; pure formatting/handle/trace tests remain cross-platform).

### 5.1 XMem ABI tests (`crates/nyxia-hle/tests/ucrt_and_gamecore_tests.rs`)

1. **Update existing end-to-end test** (`ucrt_stdio_vfs_and_gamecore_xmem_gameinput_xcrdapi_d3d12_xg_work_end_to_end`, XMem block around lines 840-865):
   - `xmem_alloc_phys: unsafe extern "win64" fn(u32, *mut u64, *mut u64) -> i32`; `let mut count = 2u64; let mut pages = [0u64; 2]; assert_eq!(xmem_alloc_phys(0, &mut count, pages.as_mut_ptr()), 1); assert_eq!(count, 2); assert!(pages[0] != 0 && pages[1] != 0 && pages[0] != pages[1]);`
   - `xmem_free_phys: unsafe extern "win64" fn(usize, *const u64) -> i32`; `assert_eq!(xmem_free_phys(2, pages.as_ptr()), 1);`
   - `xmem_stats: unsafe extern "win64" fn(u32, *mut XMemWorkingSetStatistics) -> i32`; `assert_eq!(xmem_stats(0x2000_000A, &mut stats), 1);` assert `allocated_virtual_bytes >= 1024` and `allocated_physical_bytes >= 2 * 65_536` before free (or delta if parallel tests share `XMEM_STATE` absorb with `>=`).
   - `assert_eq!(xmem_tools(), 1);`
2. **Update existing reserve/commit/map test** (`xmem_virtual_alloc_reserve_commit_subrange_and_map_physical_pages`, lines ~1035-1137):
   - `xmem_alloc_phys(0, &mut count /* 1u64 */, &mut page_id /* u64 */) == 1`; `count == 1`;
   - `xmem_map_phys: unsafe extern "win64" fn(*mut c_void, usize, *const u64) -> *mut c_void`; call `(phys_target.cast(), 1, &page_id) == phys_target.cast()`;
   - `xmem_free_phys(1, &page_id) == 1`.
3. **New `xmem_working_set_statistics_layout_and_abi_refusals` test**:
   - Compile-time/runtime layout assertions: `size_of::<XMemWorkingSetStatistics>() == 0x78`; `offset_of!(XMemWorkingSetStatistics, total_physical_bytes) == 0x00`, `allocated_physical_bytes == 0x08`, `allocated_virtual_bytes == 0x10`, `peak_allocated_bytes == 0x18`, `active_physical_pages == 0x20`, `active_mappings == 0x28`, `reserved_30 == 0x30`, `reserved_48 == 0x48`, `reserved_4c == 0x4C`, `reserved_50 == 0x50`.
   - Prefill `stats` bytes with `0xFF` (e.g. start from `[0xFFu8; 0x78]` transmute/copy into struct), call `(0x2000_000A, &mut stats) -> 1` and `(0x2000_00001, &mut stats) -> 1`; assert reserved fields and `reserved_30`/`reserved_50` are zero, `total_physical_bytes == 16 GiB`; null stats -> `0` (no fault).
   - Allocate refusals: `xmem_alloc_phys(0x180, null_mut(), &mut pages[0]) == 0`; `xmem_alloc_phys(0x280, &mut count, null_mut()) == 0`; `count = 0` -> `0`; `count = u64::MAX` -> `0` and `count` unchanged and `pages` sentinel unchanged; `count = XMEM_MAX-like huge value` e.g. `u64::MAX / 8` -> `0` quickly; valid flags `0x180`, `0x280`, `0x380` each succeed with a small count and remain distinct IDs.
   - Free: `(2, null()) == 0`; `(0, null()) == 1`; free of never-issued IDs `[u64::MAX, 0]` -> `0` (IDs ignored, but not all requested freed); mixed known+unknown `[known, u64::MAX, 0]` -> `0` with the known ID still freed and byte/page stats decremented by one page; free large `num_pages > 262_144` -> `0` without loop.
   - Map refusals without active reservation: null VA -> NULL; `num_pages == 0` -> NULL; huge count -> NULL; VA outside reservation -> NULL for both NULL and non-NULL `page_numbers`. Inside a reserved region (256 MiB `XMemVirtualAlloc` `MEM_RESERVE`): `XMemMapPhysicalPages(target, 1, null())` decommits/unmaps the range (returns `target` on success; `XMemVirtualQuery` shows `MEM_RESERVE`/reservation preserved; `active_mappings` decreases; unmapping an already decommitted range is idempotent); `XMemMapPhysicalPages(target, 1, &page_id)` with non-NULL PageArray commits the range (write/read + `XMemVirtualQuery` shows `MEM_COMMIT`; `active_mappings` increases; remapping after unmap works); `XMemMapPhysicalPages(null_mut(), 1, null())` -> NULL; partial unmap of a multi-page tracked mapping splits tracked mapping segments and leaves unmapped pages `MEM_RESERVE`; release reservation via `ctx.virtual_free`.
   - Scatter: `XMemMapPhysicalPagesScatter(null, 1, null()) == 0`; `num_pages == 0 -> 0`; huge count -> 0; array `[null_mut()] -> 0`; VA outside reservation -> `0` for both NULL and non-NULL arrays; NULL `page_numbers` unmaps every listed VA (idempotent on already-reserved pages) and removes tracked mappings (`MEM_RESERVE`); non-NULL parallel `page_numbers` with mixed nonzero/zero PFNs commits nonzero entries and unmaps zero entries (query states + `active_mappings` reflect it); all-nonzero scatter remaps after unmap; partial scatter failure after an earlier successful commit/unmap leaves kernel and tracked `active_mappings` consistent (earlier entry applied and counted, later entry fails -> `0`); release reservation.
   - Transfer: `xmem_transfer(1, 4096) == 1` and `xmem_transfer(0, 0) == 1` — proves flags value `1` is not dereferenced as a pointer (old 3-pointer memcpy would fault).
   - Tools: `xmem_tools() == 1`.
   - Use delta assertions for state-byte counters (`allocated_physical_bytes`, `active_physical_pages`) or a file-local test lock; `XMEM_STATE` is process-static so other tests in the same binary may run concurrently.

### 5.2 Trace modulation tests (`crates/nyxia-hle/src/trace.rs` unit tests)

- Add a file-local `static TEST_LOCK: Mutex<()> = Mutex::new(());` and acquire it in the existing `capped_hle_trace_stops_at_limit_and_resets_on_clear` test and every new trace test; restore previous stderr flag and `clear_hle_trace()` before returning.
- New `per_category_caps_are_gated_independent_and_reset`: with stderr disabled, `should_trace_capped(cat)` is false for every category and does not consume budget (enable then observe full limit still available); with stderr enabled, each category returns true exactly its limit times (`HLE_SLOW_WAIT_TRACE_LIMIT`, `HLE_THREAD_RESUME_TRACE_LIMIT`, `HLE_PROCESS_EXIT_TRACE_LIMIT`, `HLE_EXCEPTION_TRACE_LIMIT`, `HLE_XMEM_TRACE_LIMIT`, `HLE_CAPPED_TRACE_LIMIT`) then false; exhausting `SlowWait` does not affect `ThreadResume` or `HighFrequency` and vice versa; `clear_hle_trace()` resets all. Loops are at most ~limit+2 iterations (fast).

### 5.3 Slow waits, ResumeThread, exit/raise, XMem trace, thread summary (`crates/nyxia-hle/tests/sync_diag_tests.rs`)

Use the `TempDir`/`LooseDirVfs`/`default_memory`/`default_clock` `KernelContext` pattern and a file-local `static TRACE_LOCK: Mutex<()>` + `TraceGuard` (same shape as `overlapped_io_tests.rs`) to serialize tests that touch global trace state. Keep total added wait time ~0.6-0.9 s.

1. **`wait_diagnostics_gate_threshold_format_and_cap`**:
   - Disabled: with `TraceGuard(false)` and cleared ring, a 1 ms timed-out `ctx.wait_for_single_object`, an invalid-handle failure, a `wait_on_address` timeout, and a `sleep_condition_variable_cs` failure add nothing to `recent_hle_calls` (cleared after any handle creation/setup).
   - Enabled: `TraceGuard(true)`:
     - Fast path: signaled event `wait_for_single_object(ev, 0) == WAIT_OBJECT_0` adds no line containing `WaitForSingleObject`; immediate zero-timeout polls (`wait_for_single_object(unsignaled, 0) == WAIT_TIMEOUT`, `wait_for_multiple_objects(&[unsignaled; 2], false, 0) == WAIT_TIMEOUT`, `sleep_condition_variable_cs/srw(..., 0) == false`, `wait_on_address` timeout 0 -> `false`) add no line at all.
     - Slow timeout: unsignaled event `wait_for_single_object(ev, 120) == WAIT_TIMEOUT`; assert exactly one new `WaitForSingleObject(` line containing `h=`, `timeout_ms=120`, `result=0x102`, `waited_us=`; parse the `waited_us` decimal and assert `>= 100_000`.
     - Failure: `wait_for_single_object(0xDEAD_BEEF, 0) == WAIT_FAILED` -> line with `result=0xffffffff`.
     - `WaitForMultipleObjects`: two unsignaled events, `wait_all=false`, timeout `110` -> `WAIT_TIMEOUT`, line contains `WaitForMultipleObjects(count=2, wait_all=false, h0=`, `timeout_ms=110`, `result=0x102`, `waited_us=`; invalid args (`count=0` via direct `ctx.wait_for_multiple_objects(&[], false, 0)` -> `WAIT_FAILED`) logs `result=0xffffffff` (waited_us=0).
     - `SleepConditionVariableCS(cv, cs, 110)` -> `false`, line contains `SleepConditionVariableCS(cv=`, `cs=`, `timeout_ms=110`, `result=0`, `waited_us=` (>=100 ms). (Use boxed aligned storage like `pe_and_kernel_tests.rs` for cv/cs and initialize before use.)
     - `SleepConditionVariableSRW(cv, srw, 110, 0)` -> `false`, line contains `SleepConditionVariableSRW(cv=`, `srw=`, `timeout_ms=110`, `flags=0x0`, `result=0`, `waited_us=`.
     - `WaitOnAddress`: `AtomicU32::new(7)` with compare `7u32`, size 4, timeout `110` -> `0`, line contains `WaitOnAddress(addr=`, `size=4`, `timeout_ms=110`, `result=0`, `waited_us=`; immediate mismatch (value `8`, compare `7`, timeout 0) -> `1` with no new `WaitOnAddress` line.
     - Cap: after fresh `clear_hle_trace` with trace enabled, call invalid-handle `wait_for_single_object(0xDEAD_BEEF, 0)` `HLE_SLOW_WAIT_TRACE_LIMIT + 8` times; count ring lines containing `WaitForSingleObject(` == `HLE_SLOW_WAIT_TRACE_LIMIT` (32).
2. **`trace_ring_lock_not_held_across_blocking_wait`** (could be folded into the test above): with trace enabled, spawn a host thread that calls `ctx.wait_for_single_object(unsignaled, 150)` on a shared context; sleep 20 ms so the waiter is blocked; on the test thread time `record_hle_call("probe-entry")` + `recent_hle_calls(1)` and assert elapsed `< 50 ms` and the probe entry is present; join the waiter thread and let the event stay unsignaled (returns after ~150 ms). If the ring mutex or any waitable lock were held across the wait, the probe would stall or fail.
3. **`resume_thread_trace_reports_previous_suspend_count_and_is_gated`** (`#[cfg(target_arch = "x86_64")]`, `create_thread` requires valid guest code pointer):
   - Define `extern "win64" fn worker(_param: usize) -> u32 { 0 }`.
   - Enabled: enter ctx, create suspended thread via `abi::win64_create_thread(0, 0, worker as *const () as usize, 0, CREATE_SUSPENDED, &mut tid)`; `clear_hle_trace()` after creation (CreateThread's existing trace is unconditional); `abi::win64_resume_thread(th) == 1` -> ring contains `ResumeThread(h=` and `prev_suspend=1`; second `resume_thread` returns `0` -> `prev_suspend=0` (optional assertion); invalid handle `0xDEAD_BEEF` returns `u32::MAX` -> line contains `ResumeThread(h=0xdeadbeef)` and `FAILED` (hex formatting per `{:#x}`). Wait thread exit via `wait_for_single_object(th, 2000) == WAIT_OBJECT_0`; close handle.
   - Disabled: `TraceGuard(false)`, create suspended thread, `clear_hle_trace()`, resume once -> ring stays empty (no `ResumeThread` entry); wait exit; close.
4. **`exit_terminate_raise_trace_gated_and_capped`**:
   - Disabled: clear ring; call `abi::win64_exit_process(7)` outside `run_guest_entry` (no active landing pad, returns normally after recording exit code), `abi::win64_terminate_process(0, 8)`, and resolved `kernel32!RaiseException(0xE000_0001, 0, 0, null())` (resolve via `nyxia_hle::win32_extra::register_win32_extra_exports`/registry like `win32_tail_tests.rs` or `kernel::default_exports`); ring has no `ExitProcess(`/`TerminateProcess(`/`RaiseException(` entries.
   - Enabled: clear; `win64_exit_process(7)` -> ring contains `ExitProcess(code=7)`; clear; `win64_terminate_process(0, 8)` -> ring contains `TerminateProcess(code=8)` and does not contain `ExitProcess(`; clear; `RaiseException(0xE000_0001, 0, 0, null())` -> ring contains `RaiseException(code=0xe0000001, flags=0x0, argc=0)`.
   - Caps: clear; call `RaiseException` `HLE_EXCEPTION_TRACE_LIMIT + 5` times -> exactly `HLE_EXCEPTION_TRACE_LIMIT` ring lines containing `RaiseException(`; clear; alternate `win64_exit_process`/`win64_terminate_process` `HLE_PROCESS_EXIT_TRACE_LIMIT + 4` times -> exactly `HLE_PROCESS_EXIT_TRACE_LIMIT` lines containing `ExitProcess(`/`TerminateProcess(`.
5. **`xmem_traces_are_gated_single_line_and_capped`** (`#[cfg(target_arch = "x86_64")]` or direct `ctx` thunk resolution):
   - Resolve all seven xmem exports from a registry (`register_kernel_exports` already registers gamecore) as in `ucrt_and_gamecore_tests.rs`.
   - Disabled: clear ring; run valid allocate/free/stats/tools/transfer and a map/scatter inside a reserved region; ring stays empty.
   - Enabled: clear ring; allocate `count = 4` -> ring has exactly 1 new line, containing `XMemAllocatePhysicalPages(flags=0x180`, `num_pages_ptr=`, `page_numbers=`, `count=4`, `-> 1` (no per-page lines); map with non-NULL PageArray -> exactly 1 new line `XMemMapPhysicalPages(va=`, `num_pages=1`, `page_numbers=<ptr>`, `-> <target>` commits; map with NULL PageArray -> 1 line `XMemMapPhysicalPages(va=`, `page_numbers=0x0`, `-> <target>` decommits; scatter with non-NULL mixed PFN array -> 1 line `XMemMapPhysicalPagesScatter(vas=`, `num_pages=2`, `page_numbers=<ptr>`, `-> 1`; scatter with NULL PageArray -> 1 line `XMemMapPhysicalPagesScatter(vas=`, `num_pages=2`, `page_numbers=0x0`, `-> 1`; free known 4 -> exactly 1 new line `XMemFreePhysicalPages(num_pages=4, page_numbers=`, `-> 1`; stats -> 1 line `XMemGetWorkingSetStatistics(flags=0x2000000a, stats=`, `-> 1`; tools -> 1 line `XMemIsToolsMemAvailable() -> 1`; transfer -> 1 line `XMemTransferMemory(flags=0x1, size=4096) -> 1`. Clear ring, loop `XMemIsToolsMemAvailable()` `HLE_XMEM_TRACE_LIMIT + 5` times -> exactly `HLE_XMEM_TRACE_LIMIT` lines.
6. **`thread_summary_counts_suspended_running_exited_and_pending_handles`** (`#[cfg(target_arch = "x86_64")]`):
   - Enter ctx; spawn suspended worker via `abi::win64_create_thread(..., CREATE_SUSPENDED, &mut tid)`; `let s = ctx.handles().try_thread_summary()`: `created == 1`, `open_thread_handles == 1`, `suspended == 1`, `running == 0`, `exited == 0`, `unknown == 0`, `table_contended == false`, `pending_handles == vec![th]`.
   - `resume_thread(th) == 1`; summary: `suspended == 0`, `running == 1`.
   - `wait_for_single_object(th, 2000) == WAIT_OBJECT_0`; summary: `exited == 1`, `running == 0`.
   - Close handle; summary: `open_thread_handles == 0`, `exited == 0`, `created == 1`, `pending_handles.is_empty()`.
   - Contended path unit test in `handles.rs`: construct a `HandleTable`, insert one thread state (with `HostEvent::new(EventResetMode::Manual, false)`), hold `table.inner.lock()` (same thread), assert `table.try_thread_summary()` returns immediately with `table_contended == true`, `created == 1`, `pending_handles.is_empty()`, and zero open counts; drop guard and assert `table_contended == false`. (Covers requirement: summary can never hang if table is contended.)

### 5.4 Boot-probe timeout E2E and stdout flush

1. **`boot_probe_entry_timeout_reports_bounded_status_thread_summary_and_recent_calls`** in `crates/nyxia-app/src/boot_cli.rs` tests (`#[cfg(target_arch = "x86_64")]`, acquire `TRACE_TEST_LOCK`):
   - Build a synthetic **blocking** PE via the existing `build_synthetic_pe(false, &[], &[("KERNEL32.dll", &["GetModuleHandleW", "Sleep"])], &[], 1)` helper. Locate `iat_rva` from the import descriptor exactly as the existing ExitProcess test (`boot_cli.rs:1817-1826`).
   - Patch OptionalHeader ImageBase (file offset `0x98 + 24..0x98 + 32`) to a unique 64 KiB-aligned high base `0x0000_0002_0000_0000` before packing, because the timeout path intentionally leaks the mapped guest image and its detached blocking worker; the default ImageBase `0x0000_0001_4000_0000` would otherwise stay occupied and force unrelated tests in the same binary (such as the mock-host homebrew PE test) to relocate without a usable `.reloc` directory. Assert the timeout report shows `Entry Point VA: 0x0000000200001000` to prove the synthetic blocking PE mapped at that unique ImageBase.
   - Patch `.text` at file offset `0x200` (RVA `0x1000`) with:
     ```
     0x200: 48 83 EC 28             sub rsp, 0x28
     0x204: 31 C9                   xor ecx, ecx
     0x206: FF 15 <disp1>           call qword ptr [rip + disp1] ; GetModuleHandleW(NULL)
     0x20C: B9 FF FF FF FF          mov ecx, 0xFFFFFFFF          ; INFINITE
     0x211: FF 15 <disp2>           call qword ptr [rip + disp2] ; Sleep(INFINITE) blocks host clock sleep
     ```
     where `disp1 = iat_rva as i32 - 0x100C` (IAT slot 0) and `disp2 = (iat_rva + 8) as i32 - 0x1017` (IAT slot 1). `Sleep(INFINITE)` calls `KernelContext::sleep_ms` -> `HostClock::sleep`, so the detached worker blocks without spinning CPU; no guest fault occurs and timeout teardown does not need to join it. (A manual synthetic spin PE variant using `.text = [0xEB, 0xFE]` `jmp $` may be used in scratch verification but should not be a standard `cargo test` case because the detached thread would burn a core until the test binary exits.)
   - Pack into a temp `.szvd` with `SzvdWriter::pack_dir`; run `Instant::now(); let report = run_boot_probe(&szvd, None, BootStage::Entry, 300, None, false, true).unwrap(); let elapsed = started.elapsed();`
   - Assert `elapsed < Duration::from_secs(20)` for the generous outer bound: `run_boot_probe` performs Vulkan initialization, which can take several seconds under software lavapipe on CI, so this bound only catches gross startup/teardown hangs.
   - Separately measure the timeout phase tightly: under `#[cfg(test)]`, `static LAST_TIMEOUT_PHASE_MS: AtomicU64 = AtomicU64::new(u64::MAX)` in `boot_cli.rs`; the E2E resets it to `u64::MAX` before invoking `run_boot_probe`. In the `BootStage::Entry` path, capture `let timeout_started = Instant::now()` immediately before `rx.recv_timeout(...)`; in the `RecvTimeoutError::Timeout` arm only, store `timeout_started.elapsed().as_millis()` (saturating to `u64::MAX`) at the very end after appending status/thread summary/recent calls and after `mem::forget(_d3d_guard)`, `drop(_kernel_guard)`, `std::mem::forget(ctx)`. After `run_boot_probe` returns, assert `timeout_phase_ms >= 200 && timeout_phase_ms < 2000` (300 ms configured timeout plus small report/teardown margin; rejects multi-second timeout-path stalls while excluding software Vulkan init). The static is not written on exit/disconnect/error arms.
   - Assert report contains:
     - `Boot Probe (Stage: entry):`
     - `Status: TIMEOUT after 300 ms` (exact compatibility string)
     - `Thread Summary: created=0 running=0 suspended=0 exited=0 open_thread_handles=0 unknown=0 table_contended=false`
     - `Pending Thread Handles: (none)`
     - `Recent HLE Calls:` and, within the appended section, `GetModuleHandleW(` (the guest's first call is traced into the ring before blocking in `Sleep`, proving the report captured recent HLE calls; assert substring after the heading to avoid stderr echo confusion).
   - Clean up temp dir.
2. **`append_thread_summary_formats_contended_and_capped_handles`** (pure unit test in `boot_cli.rs`, cross-platform): construct `nyxia_hle::handles::ThreadSummary` literals and verify:
   - uncontended counts line; `pending_handles = vec![0x100, 0x104]` -> `Pending Thread Handles: 0x100, 0x104`.
   - `open_thread_handles = 20`, `pending_handles.len() = 16` -> ` (+4 more)` suffix.
   - `table_contended = true` -> `table_contended=true` and `Pending Thread Handles: (unavailable)`; counts line still shows `created`.
3. **`write_report_and_flush_writes_then_flushes`** in `crates/nyxia-app/src/main.rs` tests: mock `std::io::Write` recording events into `Rc<RefCell<Vec<String>>>`; `write_report_and_flush(&mut mock, "Status: TIMEOUT after 300 ms\n")` returns `Ok(())` and recorded events are exactly `["write:Status: TIMEOUT after 300 ms\n", "flush"]` (flush strictly after bytes). Also verify error propagation if `flush` returns `Err` (or `write_all` errors).

All added tests are deterministic (no sleeps longer than ~150 ms per wait case; total added wall time bounded to roughly 1-2 s), run on Linux and Windows x86-64 CI, and require no title files, GPU, or network.

---

## 6. Invariants, failure/refusal modes, formal-soundness checklist, gates, live verification

### 6.1 Invariants

- **I1 (ABI):** Every XMem thunk parameter list, register order, and return type matches the table in section 1.2 exactly. `ExportRegistry` names/modules in `register_gamecore_exports` are unchanged.
- **I2 (Width/count):** Page numbers and page IDs are `u64` everywhere. `XMemAllocatePhysicalPages` reads the count through `*mut u64` only after null-check; on success `*num_pages` still holds the requested count (explicit writeback) and `page_numbers[0..count]` holds `count` distinct nonzero `u64` IDs; on refusal neither is modified.
- **I3 (Bounds):** No loop runs for a count that is 0 (allocate), `> XMEM_MAX_PAGES_PER_CALL` (262_144), or fails `count.checked_mul(65_536)`; no arithmetic overflow or unchecked pointer arithmetic beyond validated ranges; no host panic/`unwrap()` on guest data or poisoned mutexes.
- **I4 (BOOL):** Every BOOL thunk returns exactly `1` or `0` in EAX; pointer thunks return either a committed/tracked VA, the unmapped VA on successful decommit, or NULL. `XMemFreePhysicalPages` returns `1` only when all requested IDs were freed.
- **I5 (State):** `XMEM_STATE` tracks physical page IDs (`u64` -> 64 KiB), mappings (VA -> bytes; unmaps remove/split tracked segments), virtual/peak bytes, and is consistent after each call including partial scatter failures; byte counters saturate; `update_peak` is called after successful allocate; stats reserve fields are always deterministic zero; the struct is exactly `0x78` bytes with fields at offsets `0x00/0x08/0x10/0x18/0x20/0x28/0x30/0x48/0x4C/0x50`.
- **I6 (Mapping):** Map/Scatter decommit/unmap via `KernelContext::virtual_free(va, total, MEM_DECOMMIT)` inside tracked reservations (NULL Map `page_numbers` and NULL Scatter `page_numbers` unmap; zero PFN in non-NULL Scatter unmap; nonzero entries unmap existing pages then commit through `KernelContext::virtual_alloc(..., MEM_COMMIT, PAGE_READWRITE)`). Commit failure returns NULL/0 and never fabricates success; tracked mappings are updated for successful entries even when a later scatter entry fails; `XMEM_STATE` is never held while calling `ctx.virtual_alloc`/`virtual_free`, guest memory reads/writes, or trace recording.
- **I7 (Diagnostics):** All new diagnostics (slow waits, `ResumeThread`, `ExitProcess`/`TerminateProcess`/`RaiseException`/`FailFast`, XMem lines) are strictly gated by `hle_trace_stderr_enabled()`; with tracing disabled they are not recorded and consume no budget. Slow-wait traces log only for waits >= 100 ms, nonzero-timeout timeouts, or failures (immediate zero-timeout polls and fast successful waits/mismatches are suppressed to avoid tight-loop noise). Per-category counters cap output (SlowWait 32, ThreadResume 32, ProcessExit 16, Exception 16, Xmem 32; existing HighFrequency 32 unchanged) and are reset by `clear_hle_trace()`. No trace call holds the ring mutex across a blocking wait; no trace call occurs while holding `HandleTable` entries lock, `suspend_count` guard, waitable locks, or SRW/CS/CV/AddressWaitTable internals. Trace formatting never dereferences guest memory. XMem emits at most one line per call regardless of `count`.
- **I8 (Non-blocking timeout):** Timeout detection is bounded by `rx.recv_timeout(timeout_ms)`; timeout teardown never acquires `PROCESS_CONTEXTS` (`_d3d_guard` forgotten), never joins the worker, never drops `KernelContext` (`forget(ctx)`), and never blocks on a guest lock; the timeout report uses `try_lock`/atomics only (`try_thread_summary`, `recent_hle_calls`) so it cannot hang if the handle table is contended; pending handles are sorted/capped for deterministic output.
- **I9 (Report/flush):** Timeout report contains exact `Status: TIMEOUT after N ms`, `Thread Summary:` line, `Pending Thread Handles:` line, and `Recent HLE Calls:` section (with `(none)` when empty), no duplicate recent-calls sections; `main.rs` writes the full report then flushes stdout explicitly before returning. In test builds the `BootStage::Entry` Timeout arm records its own timeout-phase elapsed milliseconds in `LAST_TIMEOUT_PHASE_MS` from immediately before `rx.recv_timeout` through report append and non-blocking teardown, and the E2E asserts `200 <= phase_ms < 2000` independently of the generous outer bound that covers software Vulkan initialization.
- **I10 (Clean-room/portability):** No new dependencies; no title/archive/proprietary names, machine paths, ROM paths, session IDs, or raw live logs in any committed file; new tests synthetic and cross-platform (Win64-code tests `cfg(target_arch = "x86_64")`); `lib.rs`/`mod.rs` remain thin.

### 6.2 Failure / refusal modes (must return without host fault or panic)

| Condition | XMem Allocate | XMem Free | XMem Map | XMem Scatter | XMem Stats | Tools/Transfer |
|---|---|---|---|---|---|---|
| NULL required pointer | `0` (`num_pages` or `page_numbers`) | `0` if count > 0, `1` if count == 0 & ptr NULL | NULL if `virtual_address` NULL; `page_numbers` NULL decommits/unmaps (reservation preserved) | `0` if `virtual_addresses` NULL; `page_numbers` NULL unmaps every listed VA; NULL array entry -> `0` | `0` if `stats` NULL | never fails (`1`) |
| Count == 0 | `0` | `1` (no-op) | NULL | `0` | n/a | n/a |
| Count > `XMEM_MAX_PAGES_PER_CALL` | `0`, count/buffer untouched | `0` | NULL | `0` | n/a | n/a |
| Byte-size multiply overflow | `0` | n/a | NULL | n/a (fixed 64 KiB/page) | n/a | n/a |
| Unknown page IDs | n/a (IDs generated) | ignored, but returns `0` unless all requested IDs were freed; known IDs still freed | non-NULL PageArray contents not dereferenced/validated; PFN 0 in Scatter unmaps | PFN 0 unmaps, nonzero commits; values not validated | n/a | n/a |
| VA not in tracked reservation / commit fails | n/a | n/a | NULL (no fallback to input VA) | `0` (earlier successful entries recorded/tracked) | n/a | n/a |
| No active `KernelContext` | works via global state (no ctx needed) | works | NULL | `0` | works | works |
| Wait invalid handle / args | `WAIT_FAILED` + failure trace | `WAIT_FAILED` + failure trace | false / `0` + failure trace | n/a | n/a | n/a |
| Handle table contended | `try_thread_summary` returns `table_contended=true`, only `created` valid, no block | | | | | |
| `suspend_count` contended | `unknown` incremented, other thread still classified via atomics, no block | | | | | |

### 6.3 Formal-soundness checklist (author + reviewer)

- [ ] All seven XMem thunk signatures/returns match section 1.2 exactly; no `*mut usize`/`*const usize` page-number arrays remain; `register_gamecore_exports` still exposes all 13 `xmem` names.
- [ ] `XMemWorkingSetStatistics` is `#[repr(C)]`, size `0x78`, offsets verified by tests; all public fields/items have `///` docs (rustdoc `-D warnings` clean).
- [ ] `XMemAllocatePhysicalPages` no longer indexes through R9: test with `flags = 0x180`, `num_pages = &mut count`, `page_numbers = &mut [u64; N]` succeeds with `1`, `count` unchanged, distinct nonzero IDs; zero/null/oversized counts return `0` without touching count/buffer; no host ACCESS_VIOLATION on any synthetic invalid input.
- [ ] Map/Scatter implement the public NULL=unmap/decommit contract (reservation preserved, tracked mappings removed/adjusted), nonzero PageArray entries commit after unmapping existing pages, Scatter non-NULL PFN `0` unmaps and nonzero commits, partial Scatter failures leave earlier committed/unmapped entries tracked consistently, Map returns NULL on commit failure (no old fallback to `virtual_address`); transfer never dereferences `flags`/`size`; stats takes two args (flags in ECX) and returns `1`; tools returns `1`; Free returns `0` when fewer than requested IDs were freed.
- [ ] Existing `ucrt_and_gamecore_tests.rs` XMem call sites updated; no other test expects old ABI.
- [ ] Trace gating: with tracing disabled, every new diagnostic path leaves the ring unchanged after `clear_hle_trace()`; caps exact per category and reset by `clear_hle_trace()`; no counter consumed when disabled.
- [ ] Slow-wait predicate: fast successful wait produces no line; wait `>= 100 ms`, timeout, or failure logs with `waited_us`, timeout, handle/address, result; `WaitTraceProbe` avoids `Instant::now()`/allocation when disabled.
- [ ] No lock-order violation: ring mutex never held across a blocking wait (verified by probe-during-wait test); `resume_thread` trace after `suspend_count` guard drop; `XMEM_STATE` guard dropped before guest writes/count writeback/`virtual_alloc`/`virtual_free`/trace.
- [ ] `ResumeThread` success (`prev_suspend=1`, failure `FAILED`) and exit/terminate/raise gating/cap tests pass; `TerminateProcess` is not mislabeled as `ExitProcess`.
- [ ] Thread summary counts (created/open/running/suspended/exited/unknown/contended), sorted capped pending handles, and try-lock contended test pass; no blocking calls (`lock`, `join`) in `try_thread_summary`.
- [ ] Timeout arm computes summary before `forget(ctx)`, forgets `_d3d_guard` (no `drop(_d3d_guard)` remains on timeout path), does not duplicate recent calls, keeps exact `Status: TIMEOUT after N ms`, and in test builds stores `LAST_TIMEOUT_PHASE_MS` only on the Timeout arm after report append and teardown.
- [ ] `main.rs` boot-probe path writes full report then explicitly flushes; helper unit test verifies write-then-flush order; E2E synthetic blocking PE (mapped at a unique high ImageBase so the leaked timeout mapping does not collide with the default ImageBase in later tests of the same binary) returns within the generous outer init bound, asserts tight timeout-phase latency (`200 <= phase_ms < 2000`), and verifies TIMEOUT report, thread summary, unique ImageBase entry VA, and recent `GetModuleHandleW` call.
- [ ] No detached CPU-spinning test thread in standard tests (blocking `Sleep(INFINITE)` PE used); all new tests are fast, deterministic, clean-room, and cross-platform guarded.
- [ ] `lib.rs`/`mod.rs`/d3d12/os/vfs/Cargo files untouched; clean-room/privacy scan clean.

### 6.4 Local gate commands and expected outputs

Run under the local machine lock protocol (acquire `cpu-heavy.lock` atomically before builds/tests/docs; acquire `heavy.lock` before GPU smoke/live probe; release in `finally`):

```bash
cargo fmt --all -- --check
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
cargo check --workspace --all-targets
cargo test --workspace --locked
cargo run --release -p nyxia-app -- --smoke --device 0 --validation
python -I tools/privacy_scan.py --self-test
python -I tools/privacy_scan.py .
```

Expected:
- `cargo fmt --all -- --check`: exit 0, no diff.
- `cargo doc` with `RUSTDOCFLAGS="-D warnings"`: success, zero warnings (watch new public docs in `trace.rs`, `handles.rs`, `gamecore.rs`).
- `cargo check --workspace --all-targets`: success, no new warnings.
- `cargo test --workspace --locked`: all tests pass, including updated XMem tests, new `sync_diag_tests`, trace unit tests, handles unit test, boot-probe timeout E2E, and main flush test; added wall time modest (~1-2 s).
- `--smoke --device 0 --validation`: Vulkan 1.3 smoke passes with 0 validation errors.
- `privacy_scan.py --self-test`: self-test passes; `privacy_scan.py .`: `0 hit(s)`.
- Do not pin exact test counts in `AGENTS.md`/`README.md`; record live counts only in the PR body.

### 6.5 Live scratch-probe verification plan (logs outside git, never committed)

- Author runs the live probe in a scratch directory outside the repository; stdout/stderr redirected to scratch log files outside the working tree (never added, staged, committed, or pasted raw into PR/issue comments).
- Command shape (use local archive path only as a CLI argument; do not write it into tracked files):
  `nyxia-app --boot-probe <local.szvd> --stage entry --timeout-ms 15000 --trace-hle`
- Acquire `heavy.lock` for the live probe since `BootStage::Entry` initializes the D3D12/Vulkan runtime.
- Expected clean-room observations to summarize in the PR (no raw logs/title data):
  - No `[nyxia-veh] host/external fault` / host ACCESS_VIOLATION report from the XMem boundary; wall time bounded by the 15 s probe timeout plus small teardown.
  - Either the probe advances past the XMem boundary and surfaces the next live API boundary with trace lines, or it completes and prints the flushed `Status: TIMEOUT after 15000 ms` report including `Thread Summary:` (created/running/suspended/exited counts, pending handles or none) and `Recent HLE Calls:`.
  - Capped `XMemAllocatePhysicalPages(... ) -> 1` (or failure-with-reason) single-line trace appears at most 32 times; no per-page spam; no unbounded log growth; diagnostics show `ResumeThread(h=..., prev_suspend=...)` when guest threads are resumed and slow-wait lines only for waits that block >= 100 ms / time out / fail.

---

## 7. Pitfalls found in the actual code (at `e91127d`)

1. **Argument-register aliasing is the crash, not just a type mismatch.** Old `win64_xmem_allocate_physical_pages` reads RDX (guest count pointer) as loop count, R8 (guest output buffer) as page size, and R9 as `page_numbers`; `*page_numbers.add(i)` faults before any trace line (`gamecore.rs:803-834`, trace only at 828-832).
2. **Old `XMemMapPhysicalPages` fabricates success**: if `ctx.virtual_alloc` commit returns 0 it returns `virtual_address` anyway (`gamecore.rs:879-883`), and rejects NULL `page_numbers` / `num_pages == 0`; Scatter never commits (`921-929`). New code must return NULL/0 on commit failure.
3. **Old `XMemTransferMemory` dereferences flags**: 3-arg memcpy expects `(dst, src, size)` while guest sends `(flags=1, size)` in RCX/RDX (`1098-1112`) — copying from address 1 is a latent host fault even when size is small. New thunk must not touch memory at all.
4. **Old `XMemGetWorkingSetStatistics` writes to the flags value**: 1-arg thunk reads RCX (`0x2000000A`) as `stats` pointer (`1114-1137`), and the 48-byte struct (`718-734`) is smaller than the guest-read offsets (`0x48`/`0x4C`, buffer >= `0x78`). Also returns `S_OK` (0) instead of BOOL.
5. **`XMemIsToolsMemAvailable` returns 0** (`1139-1141`), a latent guest assert/int3; must return 1.
6. **Timeout teardown lock:** `boot_cli.rs:468` calls `drop(_d3d_guard)` before `drop(_kernel_guard)`/`forget(ctx)` (`468-470`); `D3D12RuntimeGuard::drop` locks process-global `PROCESS_CONTEXTS` (`crates/nyxia-d3d12/src/exports.rs:43,51-61`). Replace with `std::mem::forget(_d3d_guard)` on the timeout path; keep `forget(ctx)` and detached worker handle. Also `_d3d_guard`/worker clone refcounts mean ordinary drop would only lock the mutex, not drop the last Arc, but the mutex acquisition itself is the hazard.
7. **Report ordering/flush:** `Status: TIMEOUT` is only written into the in-memory `out` String; recent HLE calls are appended after the `match` only when `trace_hle` is true (`boot_cli.rs:486-488`), and `main.rs:184-198` uses `print!("{report}")` with no explicit `stdout().flush()`. Timeout path must append thread summary + recent calls itself, avoid duplicate append, and `main` must write+flush explicitly.
8. **Unconditional `record_hle_call` sites vs “strictly gated” tests:** `record_hle_call` always pushes to the ring (stderr echo inside it is gated) — existing sites include `CreateThread` (`kernel.rs:3486`), `ExitProcess` (`kernel.rs:4199`, also reached by `TerminateProcess` and mislabeled), `RaiseException` (`win32_extra.rs:1410`), `CreateFile*`/`LoadLibrary*`/`GetModuleHandle*` etc. Existing tests assert an empty ring when tracing is disabled (`dstorage_x_tests.rs:609-618`, `overlapped_io_tests.rs:284`). Therefore all new diagnostics — and the converted `ExitProcess`/`TerminateProcess`/`RaiseException` sites — must check the gate/cap *before* calling `record_hle_call`; do not leave the old unconditional `record_hle_call` in the exit/raise paths. `CreateThread`'s existing line is left as-is; sync tests that check empty ring when disabled must `clear_hle_trace()` *after* creating a thread and before resuming.
9. **Global trace state and parallel tests:** `HLE_TRACE_RING`, stderr flag, and counters are process-static; tests in one binary run in parallel. Existing `trace.rs` test does not hold a lock. Add a file-local `TEST_LOCK` in `trace.rs` tests and `TRACE_LOCK`/`TraceGuard` in `sync_diag_tests.rs` (pattern already in `overlapped_io_tests.rs`/`dstorage_x_tests.rs`), restore previous stderr flag, and `clear_hle_trace()` at start/end. `clear_hle_trace()` must reset all new per-category counters.
10. **`XMEM_STATE` is a process-global `LazyLock<Mutex<XMemState>>`** (`gamecore.rs:756-761`); tests in the same integration binary share it. Use delta/`>=` assertions for byte counters and unique page IDs; keep poison recovery (`unwrap_or_else(|e| e.into_inner())`). Do not hold `XMEM_STATE` across `ctx.virtual_alloc` (which locks `ctx.allocations`), guest memory writes, or trace recording; compute IDs/update state, drop guard, then write guest output; for free, read IDs into a local `Vec<u64>` before locking to mutate state.
11. **`resume_thread` signals `start_gate` while holding the `suspend_count` guard** (`kernel.rs:1563-1575`); keep that behavior but capture `prev` and drop the guard before tracing so no lock is held during `record_hle_call`/stderr I/O. `SuspendThread` in `win32_extra.rs:284-287` is a stub returning 0 and does not modify `ThreadHandleState`; out of scope, note as known limitation (the live `CREATE_SUSPENDED` (`flags=0x4`) threads are released via `ResumeThread`).
12. **Wait methods and existing tests:** `wait_multiple` returns `Ok(MultiWaitResult::TimedOut)` for timeout (not `Err`), so timeout detection uses the result code (`WAIT_TIMEOUT`, bool false, `!woken`) rather than error; `sleep_condition_variable_cs/srw` reacquire the CS/SRW after waiting, so measure/probe until function return. `threadpool.rs:418-423` calls `wait_for_single_object` with slice timeouts, and `win32_extra.rs` `WaitForSingleObjectEx` forwards to `ctx.wait_for_single_object`; the category cap prevents spam. Existing tests use 0 ms `wait_for_single_object` polls expecting `WAIT_TIMEOUT` (`pe_and_kernel_tests.rs`, `dstorage_x_tests.rs`) — only trace behavior changes, not return values.
13. **Existing XMem tests must change together with the thunks:** `ucrt_and_gamecore_tests.rs:845-864` uses `*mut usize`, 4-arg allocate, 1-arg stats, expects `0` returns, and `xmem_tools() == 0`; `:1035-1137` uses old 4-arg allocate/5-arg map/`i32 == 0` returns and `usize` page IDs. Update both; `make_registry()` there resolves through `register_kernel_exports` which already calls `register_gamecore_exports`.
14. **Toolchain/rustdoc/cleanup:** workspace is Rust 1.88, edition 2024 (let-chains already used, `offset_of!` stable); `RUSTDOCFLAGS="-D warnings"` means new public structs/enums/fields/functions/constants in `trace.rs`, `handles.rs`, `gamecore.rs` need docs and valid intra-doc links. Keep imports used (`E_INVALIDARG`/`E_POINTER`/`S_OK` remain used elsewhere in `gamecore.rs`; remove only if truly unused). Run `cargo fmt` only through normal workspace fmt check (no exotic module rewrites); new files must contain no absolute machine paths or non-ASCII-looking log fixtures beyond existing conventions.
15. **Boot-probe E2E helper reuse:** `boot_cli.rs` tests already have `build_synthetic_pe` (`.text` at file 0x200/RVA 0x1000) and the IAT-offset patching pattern (`boot_cli.rs:1750-1757`, `1815-1826`) plus `TRACE_TEST_LOCK`. Use those rather than a new PE builder. A blocking PE calling `GetModuleHandleW(NULL)` then `Sleep(0xFFFF_FFFF)` gives a deterministic recent HLE call and no CPU spin in CI; `Sleep`'s `HostClock::sleep` blocks the detached host thread until process exit, so no join/teardown hang. Avoid a standard-test `EB FE` spin PE because its detached worker keeps running until the test binary exits.
