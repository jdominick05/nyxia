# macOS/Darwin `nyxia-os` platform layer plan (issue #143)

- Issue: #143 — `feat(macos): Darwin nyxia-os platform layer (HostMemory/Clock/Thread/PageWatch, 16 KiB page compatibility)`
- Branch: `feat/143-macos-os-layer`
- Base: `main` at `118f89d`
- Role: 0-CPU read-only planner (no builds, tests, GPU or log files were run to produce this plan)
- Scope: `crates/nyxia-os` macOS backend, default platform wiring, macOS thread naming, and tests. No changes to `nyxia-hle`, `nyxia-app`, `nyxia-d3d12`, Cargo manifests/lockfile, or the existing Windows/Linux backends.
- Clean-room: repository source plus public Apple/POSIX/BSD documentation and headers only (XNU `sys/mman.h`, XNU `bsd/kern/kern_mman.c` and `osfmk/vm/vm_map.c`, Apple `libpthread` sources, Apple/BSD man pages, `libc` 0.2.191 public API surface). No external emulator/runtime code, no title data, no machine paths, no raw logs, no session IDs. All tests use synthetic data and clean-room machine words only.

---

## 1. Read-only findings at base `118f89d`

### 1.1 Existing `nyxia-os` structure

- `crates/nyxia-os/src/memory.rs` defines the neutral traits/helpers:
  - `ALLOCATION_GRANULARITY = 64 * 1024`.
  - `MemoryProtection::{NoAccess, ReadOnly, ReadWrite, Execute, ExecuteRead, ExecuteReadWrite}`.
  - `VirtualRegion { base, size, write_watch }` with `pub(crate)` construction via `from_raw`.
  - `validate_reserve_args(size, alignment)`: rejects `size == 0`, non-power-of-two alignment or alignment `< 64 KiB`, and sizes not a multiple of 64 KiB; `alignment == 0` defaults to 64 KiB; returns effective alignment.
  - `validate_subrange(region, offset, size, page_size)`: rejects `size == 0`, non-multiples of `page_size` for `offset` or `size`, `offset + size` overflow (`InvalidArgument`), and `end > region.size()` (`InvalidAddress`); returns `base + offset`.
- `linux.rs` uses `sysconf(_SC_PAGESIZE)` with a `4096` fallback, validates all subranges against `self.page_size`, reserves `size + align` of anonymous `PROT_NONE` and trims leading/trailing slack with `munmap`, treats `reserve_at` hints as advisory (`mmap` without `MAP_FIXED`, verify returned alignment, fall back), implements `commit`/`protect` as `mprotect`, `decommit` as `mprotect(PROT_NONE)` + `madvise(MADV_DONTNEED)`, and ignores `write_watch` in `reserve_watched` (returns `write_watch = false`). `LinuxPageWatch` returns `Unsupported` for all four methods. `LinuxClock` uses `clock_gettime(CLOCK_MONOTONIC)` nanoseconds with `frequency_hz = 1_000_000_000`.
- `windows.rs` mirrors the same trait contract with `VirtualAlloc`/`VirtualProtect`/`VirtualFree`, `MEM_WRITE_WATCH` + `GetWriteWatch`, and QPC clock; `reserve_watched` sets `write_watch = true`.
- `lib.rs` has cfg arms only for `windows` and `target_os = "linux"` for modules, re-exports, `default_memory()`, `default_page_watch()`, and `default_clock()`. On any third target the functions have no arm and fail to compile (empty body vs boxed return type). `default_thread()` always returns `StdHostThread`.
- `thread.rs` `apply_os_thread_name(name)` records the full neutral name in thread-local `THREAD_NAME` and, only on Linux, calls `prctl(PR_SET_NAME)` with a 15-byte truncation and NUL replacement. `set_current_name`/`spawn` reject NUL bytes. Windows does no OS naming.
- `crates/nyxia-os/Cargo.toml` already has `libc` under `cfg(unix)`; no dependency additions are needed. `libc = 0.2.191` in the lockfile exposes all required macOS symbols: `MAP_JIT`, `MADV_FREE`, `mach_absolute_time`, `mach_timebase_info` (with `mach_timebase_info { numer, denom }`), `pthread_setname_np`, `pthread_getname_np`, `pthread_jit_write_protect_np`, `pthread_jit_write_protect_supported_np`. `mach_absolute_time`/`mach_timebase_info` are marked `#[deprecated]` in `libc` (alternative crate `mach2`), so calls need a narrowly scoped `#[allow(deprecated)]`; no new dependency is added.

### 1.2 Callers and guest page-size assumptions

- `crates/nyxia-hle/src/kernel.rs`:
  - `GuestAllocation` stores `page_size: usize`, `committed_bits`, `page_protections`, and is initialized in `virtual_alloc` with `let page_size = self.memory.page_size();`. It uses that single value as the guest page granularity for commit rounding, protection indexing, decommit, `query_virtual_region`, and `query_virtual_allocation`.
  - `virtual_alloc` reserves with `align_up(size, ALLOCATION_GRANULARITY)` and `reserve_at(hint, reserve_size, ALLOCATION_GRANULARITY)`, then commits with `align_up(size, page_size)` and calls `HostMemory::commit`/`protect`/`decommit` using `alloc.page_size`.
  - On a 16 KiB host page this means the HLE tracker itself switches to 16 KiB pages: all calls it issues to `HostMemory` are host-page multiples, and `VirtualQuery` reports 16 KiB-multiple region geometry. Guest-visible 4 KiB semantics are not preserved: a guest `VirtualProtect(addr, 4096, ...)` or 4 KiB `MEM_DECOMMIT` is rounded up by HLE to the containing 16 KiB host page and changes neighboring guest 4 KiB pages. That is an HLE-layer gap, not an OS-layer bug, because the OS page primitive cannot protect sub-pages.
- `crates/nyxia-hle/src/loader.rs`: takes `page_size = memory.page_size()`; computes `commit_size = align_up(image_size, page_size)` and `reserve_size = align_up(commit_size, 64 KiB)`; commits the whole image RW; computes per-page protections with `compute_page_protections` (union of section R/W/X bits per page) and applies them as page-multiple `protect` runs; patches static TLS index and delay-import slots with page-multiple temporary `protect` calls. On 16 KiB pages every call is host-page aligned and valid, but sections sharing a 16 KiB host page receive the union of permissions (coarser, potentially W+X on a shared page).
- `crates/nyxia-hle/src/gamecore.rs` (XMem): `XMEM_PAGE_SIZE_DEFAULT = 65_536`; XMem virtual/physical page mapping calls `virtual_free(va, 65536, MEM_DECOMMIT)` and `virtual_alloc(va, 65536, MEM_COMMIT, PAGE_READWRITE)`. 64 KiB is a multiple of 16 KiB, so XMem ranges are host-page aligned.
- `crates/nyxia-hle/src/tls_bridge.rs` is `#[cfg(all(windows, target_arch = "x86_64"))]` (not compiled on macOS); its 4 KiB `PAGE_SIZE` constant is Windows-only and does not affect this slice.
- `crates/nyxia-app/src/boot_cli.rs`, `runtime.rs`, `smoke.rs`, `bench.rs`, `demo3d.rs` obtain `default_memory()`/`default_clock()` and pass them into `KernelContext`; no app API changes are required. The GUI's eframe feature set is a later app-layer slice.
- Existing tests:
  - `crates/nyxia-os/tests/os_tests.rs` parameterize memory operations by `mem.page_size()` and already work for any power-of-two page size ≥ 4096; its page-watch test has explicit `cfg(windows)` and `cfg(target_os = "linux")` branches, leaving macOS to just reserve/free (no assertion). It must stay untouched.
  - Some `nyxia-hle`/`nyxia-app` tests hard-code 4096/8192 guest geometry (e.g. virtual allocation query tests and `virtual_protect(addr, 4096, ...)`); on a native 16 KiB-page macOS host these will observe 16 KiB geometry. That is a follow-up HLE parameterization task, out of scope here; it must be recorded honestly rather than worked around by lying about `page_size()`.

---

## 2. Design decisions

### 2.1 `DarwinMemory`: page size and 4 KiB guest vs 16 KiB host compatibility

**Decision: host-page granularity only, explicitly reported; reject unaligned subranges; never round.**

- `DarwinMemory::new()` queries `libc::sysconf(libc::_SC_PAGESIZE)`. On native Apple Silicon this returns `16384`; on a 4 KiB page configuration (Intel or a compatibility environment that reports 4 KiB) it returns `4096`. If the call fails or returns a non-power-of-two/smaller-than-4-KiB value, fall back to `4096` (defensive; documented). Store it in `page_size`. `page_size()` returns this value; `allocation_granularity()` returns `ALLOCATION_GRANULARITY` (64 KiB).
- Do **not** hard-code 16 KiB and do **not** map 4 KiB guest pages to 16 KiB host pages inside the OS layer.
- **Invariants:**
  1. `page_size` is a power of two, `>= 4096`, and (for any macOS host where reservations are possible) divides `ALLOCATION_GRANULARITY = 64 KiB`. `reserve_internal` additionally rejects (with `InvalidArgument`) any validated `size`/`align` that is not a multiple of `self.page_size` if a future host page ever exceeded 64 KiB.
  2. Every `commit`/`protect`/`decommit` subrange is validated by `validate_subrange(region, offset, size, self.page_size)`. Any offset or size that is not a multiple of the host page size (for example a 4 KiB request on a 16 KiB host) returns `OsError::InvalidArgument` and touches no memory. `end > region.size()` returns `OsError::InvalidAddress`.
  3. `reserve`/`reserve_at` return regions whose `base` is aligned to the validated `alignment` (≥ 64 KiB, hence host-page aligned) and whose `size` is a multiple of 64 KiB (hence host-page aligned). Slice sizes passed to `munmap` are host-page multiples.
  4. No partial host page is ever rounded up or down. This guarantees the OS layer can never silently change protection/commit state of a neighboring guest 4 KiB page that shares a 16 KiB host page.
- **Guest compatibility consequence (explicit):** the OS layer exposes host granularity through `page_size()` so callers can track host pages. HLE already derives its tracker granularity from `memory.page_size()`, so on macOS it tracks 16 KiB pages consistently and produces only host-page-aligned requests; XMem's 64 KiB pages are unaffected. True guest 4 KiB protection/decommit semantics cannot be represented by whole-host-page `mprotect`/`madvise` and require a follow-up HLE slice (see §7): separate guest page size (4 KiB) from host page size, track guest-level commit/protection bits, coalesce guest permissions to host pages conservatively (avoiding union-created W+X on executable pages), and defer or emulate partial-page decommit/zeroing without releasing a shared host page.
- `reserve_watched`: delegates to the same reservation path with `write_watch = false` (same as Linux). Since `DarwinPageWatch` is unsupported, claiming a watched region would be fake state.

### 2.2 `DarwinMemory`: operations and error mapping

Struct: `#[derive(Debug)] pub struct DarwinMemory { page_size: usize }` with `new()`, `Default`, and `impl HostMemory for DarwinMemory`.

**Reserve (`reserve_internal(size, alignment, write_watch)`):**

1. `let align = validate_reserve_args(size, alignment)?;` then check host-page multiple invariant above.
2. `let total = size.checked_add(align).ok_or(InvalidArgument("size + alignment overflow"))?;` (both are multiples of 64 KiB, so `total` is a host-page multiple).
3. `mmap(null_mut(), total, PROT_NONE, MAP_PRIVATE | MAP_ANON, -1, 0)`.
   - Failure: if `last_os_error().raw_os_error() == Some(libc::ENOMEM)` → `OsError::OutOfMemory`; otherwise `OsError::Io(last_os_error())`.
4. Compute `aligned = align_up(raw_addr, align)` using checked/mask arithmetic (`raw_addr` is non-null page-aligned). `prefix = aligned - raw_addr`; `suffix = (raw_addr + total) - (aligned + size)` (equivalently `align - prefix`). Both are non-negative host-page multiples because `raw_addr`, `total`, `align`, `size` and `aligned` are host-page multiples.
5. `munmap(raw, prefix)` if `prefix > 0`; `munmap(aligned + size, suffix)` if `suffix > 0`. On failure return `OsError::Io(last_os_error())` (cannot happen for an own page-aligned mapping, but do not silently ignore).
6. Return `VirtualRegion::from_raw(aligned, size, write_watch)`. Because `align >= 64 KiB` is a power of two and `mmap` returns a page-aligned address, `aligned` is never null and `aligned + size` does not wrap for any realistic mapping; keep `checked_add`/`checked_mul` where inputs are caller-controlled.

**Reserve at hint (`reserve_at(preferred_base, size, alignment)`):**

1. Validate with `validate_reserve_args(size, alignment)?` to get `align`.
2. If `preferred_base` is `Some(hint)` with `hint != 0` and `hint.is_multiple_of(align)` (which implies host-page alignment):
   - Call `mmap(hint as *mut c_void, size, PROT_NONE, MAP_PRIVATE | MAP_ANON, -1, 0)` **without `MAP_FIXED`**. The hint is advisory; macOS may return the hint or another address and never replaces existing mappings.
   - If it succeeds: check `addr = raw as usize`. If `addr.is_multiple_of(align)`, return `VirtualRegion::from_raw(addr, size, false)`. Otherwise `munmap(raw, size)` and fall through to the aligned reservation path.
   - If `mmap` fails, fall through. A busy or unaligned hint must not fail the call.
3. Otherwise call `self.reserve(size, alignment)`.

**Commit and protect (`commit` / `protect`):**

1. Reject `region.base() == 0 || region.size() == 0` with `OsError::InvalidAddress`.
2. `let addr = validate_subrange(region, offset, size, self.page_size)?;`
3. `mprotect(addr as *mut c_void, size, to_darwin_prot(prot))`.
   - `to_darwin_prot` mirrors Linux: `NoAccess → PROT_NONE`, `ReadOnly → PROT_READ`, `ReadWrite → PROT_READ|PROT_WRITE`, `Execute → PROT_EXEC`, `ExecuteRead → PROT_READ|PROT_EXEC`, `ExecuteReadWrite → PROT_READ|PROT_WRITE|PROT_EXEC`. (XNU implies `PROT_READ` for executable/writable requests internally; no extra flag is needed.)
   - Error mapping helper `map_mprotect_err(prot, errno)`:
     - `rc == 0`: `Ok(())`.
     - Executable protection (`Execute`/`ExecuteRead`/`ExecuteReadWrite`) denied with `EACCES`, `EPERM`, or `ENOTSUP`: `OsError::Unsupported("executable memory protection denied by macOS code-signing/W^X policy")` (see §2.3).
     - `ENOMEM`: `OsError::InvalidAddress` (XNU `mprotect` reports invalid/unmapped address ranges as `ENOMEM`; our structural validation already passed, so this is a stale/fabricated region or unmapped range).
     - Any other errno: `OsError::Io(std::io::Error::from_raw_os_error(errno))`.
4. `commit` on a reserved `PROT_NONE` range simply raises protection; anonymous pages fault in zero-filled on first access. `protect` on a committed range only changes protection. No separate backing object or bookkeeping is kept in `DarwinMemory` (stateless, like Linux/Windows).

**Decommit (`decommit`):**

1. Reject zero base/size with `InvalidAddress`; validate subrange with host page size.
2. `mprotect(addr, size, PROT_NONE)` first; on error use the same mapping as above (no executable prot).
3. `madvise(addr, size, libc::MADV_FREE)`.
   - **Darwin-specific finding:** XNU implements `MADV_DONTNEED` as `VM_SYNC_DEACTIVATE` only (deactivation advice, contents are not discarded), whereas `MADV_FREE` performs `VM_SYNC_KILLPAGES`, which discards resident pages of a private anonymous object so later accesses fault zero-filled. Therefore decommit uses `MADV_FREE`, **not** `MADV_DONTNEED` (using `MADV_DONTNEED` would leave stale data visible after re-commit and violate decommit zero-fill expectations).
   - If `madvise` fails, return `OsError::Io(last_os_error())`. The range remains `PROT_NONE`; do not return fake success. (Partial-state note documented in §5.)
   - Known limitation to document in rustdoc/plan: for a private anonymous mapping shared after `fork()` (COW), XNU limits `KILLPAGES` and may only deactivate; decommit zero-fill on re-commit is guaranteed for the normal unshared process mapping tested here, not across forked COW aliases.

**Free (`free`):**

1. Reject `region.base() == 0 || region.size() == 0` with `InvalidAddress`.
2. `munmap(region.base() as *mut c_void, region.size())`; failure → `OsError::Io(last_os_error())`. The region owns exactly `[base, base + size)` because reserve trimmed the over-allocation; no protection change is needed before unmap.

**Error summary for `DarwinMemory`:**

| Situation | Variant |
|---|---|
| zero size, unaligned size/alignment, alignment < 64 KiB / non-power-of-two, size not 64 KiB multiple, host-page multiple violation, `offset`/`size` not host-page multiple, `offset + size` overflow | `OsError::InvalidArgument(&'static str)` |
| `end > region.size()`, zero/null region on commit/protect/decommit/free, `mprotect` reporting `ENOMEM` | `OsError::InvalidAddress` |
| `mmap` fails with `ENOMEM` | `OsError::OutOfMemory` |
| executable `mprotect` denied with `EACCES`/`EPERM`/`ENOTSUP` | `OsError::Unsupported(&'static str)` |
| other `mmap`/`mprotect`/`madvise`/`munmap` failures | `OsError::Io(std::io::Error::last_os_error())` |

### 2.3 Executable memory and W^X on macOS (honest initial behavior)

Public Apple facts:
- XNU `mmap` requires `MAP_JIT` to be combined with `MAP_ANON | MAP_PRIVATE`, rejects `MAP_FIXED`/`MAP_SHARED`, and checks the code-signing monitor (`vm_map_csm_allow_jit`); a denial returns `EPERM`. Under Hardened Runtime, `MAP_JIT` requires the `com.apple.security.cs.allow-jit` entitlement.
- On Apple Silicon, `MAP_JIT` mappings use per-thread write protection: `pthread_jit_write_protect_np(0)` makes the thread's JIT mapping writable, `pthread_jit_write_protect_np(1)` restores execute access; support is reported by `pthread_jit_write_protect_supported_np()`. `mprotect` that adds `PROT_EXEC` to non-JIT memory can be denied (`EACCES`/`EPERM`) by macOS code-signing/hardened-runtime policy, and simultaneous writable+executable pages are generally disallowed on Apple Silicon.
- `MAP_JIT` is a creation-time flag; it cannot be added later via `mprotect`. Applying `MAP_JIT` to every reservation would subject ordinary read/write data mappings to per-thread JIT write protection (writes fault while the thread is write-protected) and would fail outright (`EPERM`) in hardened processes lacking the JIT entitlement, breaking ordinary memory allocation.

**Decision for this slice:**
- `reserve`/`reserve_at` always use plain `MAP_PRIVATE | MAP_ANON` `PROT_NONE` (no `MAP_JIT`). The trait has no executable-capability reservation hint, and `HostMemory::reserve` is also used for ordinary data memory.
- `commit`/`protect` pass the corresponding `mprotect` protection bits (`Execute`, `ExecuteRead`, `ExecuteReadWrite` as in §2.2). If the OS refuses executable protection, return `OsError::Unsupported` (or `Io` for unexpected errno); **never** downgrade `ExecuteReadWrite` to `ReadWrite`/`ExecuteRead` and **never** report success when the page is not executable.
- Documentation in `macos.rs` will state:
  - In non-hardened/development test binaries, `mprotect` with `ExecuteRead` may succeed on some configurations; in hardened-runtime binaries without entitlements it will be refused. `ExecuteReadWrite` additionally depends on W^X policy and is expected to be refused on Apple Silicon hardened configurations (and possibly in general with unsigned executable pages).
  - Guest code execution on macOS (PE loader emitting `ExecuteRead` sections, XMem, generated code) needs a **follow-up** executable-memory capability built around `MAP_JIT` (reservation chosen at creation time, JIT entitlement for the app bundle) plus per-thread `pthread_jit_write_protect_np` toggles around writes/code patching and before execution, and consideration of Rosetta/native guest ABI execution. This slice does not fake that support.
- **Test expectations (no fake success):** executable tests attempt `commit`/`protect(ExecuteRead)` and (separately) `ExecuteReadWrite`. Accept either `Ok(())` or `Err(OsError::Unsupported(_))` / `Err(OsError::Io(e))` with `EACCES`/`EPERM`; any other error fails the test. If `Ok`, verify the mapping is readable/writable as applicable (write pattern then read back; for `ExecuteReadWrite` write+read after protection). Do not execute newly written arm64 code from anonymous memory in tests (unsigned executable pages can terminate the process on Apple Silicon); keep the existing x86_64-only clean-room execution test in `os_tests.rs` unchanged, and on `cfg(target_arch = "x86_64")` optionally attempt the existing clean-room stub only if protection succeeded.

### 2.4 `DarwinClock`

Public Apple facts:
- `mach_absolute_time()` returns monotonic ticks; `mach_timebase_info(&info)` returns `numer`/`denom` such that nanoseconds = `ticks * numer / denom` (Apple Silicon is typically `125/3`, i.e. 24 MHz; Intel `1/1`, 1 GHz). `mach_timebase_info` returns `KERN_SUCCESS` (0) on success.

**Decision:**
- `#[derive(Debug, Clone, Copy)] pub struct DarwinClock { numer: u32, denom: u32, frequency_hz: u64 }`.
- `new()` (and `Default` → `new()`):
  - Call `#[allow(deprecated)] unsafe { libc::mach_timebase_info(&mut info) }` with zero-initialized `libc::mach_timebase_info { numer: 0, denom: 0 }`.
  - If return is `KERN_SUCCESS` and both `numer > 0` and `denom > 0`, use them; otherwise fall back to `numer = 1, denom = 1` (still a monotonic 1 GHz-equivalent interpretation; documented defensive fallback, never panics).
  - Compute `frequency_hz` in `u128`: `scaled = 1_000_000_000u128 * denom as u128`; `freq = (scaled + numer/2) / numer` (rounded to nearest; exact for Apple Silicon `24_000_000` and Intel `1_000_000_000`), clamp to `>= 1` and store as `u64`.
- `now_ticks()` returns `#[allow(deprecated)] unsafe { libc::mach_absolute_time() }`. It is monotonic; no zero-on-error trick is needed since the Mach call cannot fail.
- `frequency_hz()` returns the cached `frequency_hz`.
- Override `now_nanos()` to use the exact rational conversion:
  `((u128::from(ticks) * u128::from(self.numer)) / u128::from(self.denom)) as u64` (saturating/truncating cast on the final `u64`). Justification: `HostClock::now_nanos` default divides `ticks * 1e9 / frequency_hz`; for timebases exactly expressible as an integer Hz (Apple Silicon 125/3 → 24 MHz; Intel 1/1 → 1 GHz) this is identical, while the exact rational override remains correct even if a future timebase is not exactly representable as an integer Hz. `u128` product cannot overflow (`u64::MAX * u32::MAX < u128::MAX`).
- `sleep(duration)` calls `std::thread::sleep(duration)`.

### 2.5 `DarwinPageWatch`

- `#[derive(Debug, Default)] pub struct DarwinPageWatch;` with `pub const fn new() -> Self`.
- `impl PageWatch` returns `Err(OsError::Unsupported("macOS dirty-page watch is not implemented on Mach VM"))` (or an equally explicit `'static` message) for `register_watch`, `poll_dirty_pages`, `reset_dirty_pages`, and `unregister_watch`. No state, no hashing, no fake handles.
- Rustdoc design notes (explicit macOS notes, consistent with the Linux stub):
  - Mach VM has no public `MEM_WRITE_WATCH`/`GetWriteWatch` or `userfaultfd`-style write-protect fault API. `mincore` can report `MINCORE_MODIFIED`/`MINCORE_REFERENCED` snapshots per host page, but it is a residency/modified query (16 KiB host granularity) with no atomic per-range dirty-bit reset and no callback; it cannot supply `PageWatch`'s poll/reset semantics reliably.
  - Trap-based alternative (future dedicated slice): write-protect pages read-only (`mprotect(PROT_READ)`) and catch write faults via an in-process `SIGSEGV` `SA_SIGINFO` handler or Mach exception port, record the faulting host-page address, restore write access, and re-arm on reset. Risks: async-signal-safety, coexistence with language runtimes, hardened-runtime/JIT restrictions, and 16 KiB host granularity vs 4 KiB guest pages; not suitable as a stub-quality addition here.
  - Mach `VM_PROT_TRACE`/region-info calls are not a user-space dirty-page watch.
- `reserve_watched` remains available and returns a plain reservation (`write_watch == false`). Existing `os_tests.rs` macOS path (`reserve_watched` + free) still passes because it does not assert success of `register_watch` on macOS.

### 2.6 Thread naming (`thread.rs`)

- Public `HostThread` API and neutral `THREAD_NAME`/`current_thread_name()` behavior stay unchanged. The neutral getter continues returning the full original name (as today on Linux/Windows).
- In `apply_os_thread_name(name)` add a `#[cfg(target_os = "macos")]` block:
  - macOS `pthread_setname_np(const char *name)` sets the calling thread's name; the pthread name buffer is `MAXTHREADNAMESIZE = 64` bytes including the NUL terminator (so at most 63 bytes of content; `libpthread` copies with `strlcpy(..., MAXTHREADNAMESIZE)`). Passing longer strings can be rejected by the kernel `proc_info` path.
  - Build a `[u8; 64]` zero-initialized buffer. Compute `end = name.len().min(63)`, then while `end > 0 && !name.is_char_boundary(end)` decrement `end` so multi-byte UTF-8 is never split. Copy `name.as_bytes()[..end]`, mapping any interior `0` byte to `b'_'` defensively (callers already reject NUL); remaining buffer bytes stay zero, giving a NUL-terminated C string ≤ 63 bytes. Call `libc::pthread_setname_np(buf.as_ptr().cast::<libc::c_char>())`. Naming is best-effort debug metadata (like Linux `prctl`), so ignore the return code; the neutral thread-local name is still recorded first.
- Linux `prctl` block and Windows no-op behavior remain byte-for-byte unchanged.

### 2.7 `lib.rs` wiring and unsupported-target coverage

- Add `#[cfg(target_os = "macos")] pub mod macos;` and `#[cfg(target_os = "macos")] pub use macos::{DarwinClock, DarwinMemory, DarwinPageWatch};` mirroring `linux`/`windows`.
- Add `#[cfg(target_os = "macos")]` arms to `default_memory()` (`Box::new(DarwinMemory::new())`), `default_page_watch()` (`Box::new(DarwinPageWatch::new())`), and `default_clock()` (`Box::new(DarwinClock::new())`). Exact same braces/pattern as existing arms.
- Add `#[cfg(not(any(windows, target_os = "linux", target_os = "macos")))] compile_error!("nyxia-os supports Windows, Linux, and macOS targets");` so an unsupported target fails with one clear diagnostic instead of an empty-body type error in `default_*`; Windows and Linux compilations are unaffected.
- Leave `default_thread()` unchanged (`StdHostThread`).

---

## 3. File-touch matrix

### Created
- `crates/nyxia-os/src/macos.rs` — `DarwinMemory`, `DarwinClock`, `DarwinPageWatch`, macOS design notes/rustdoc, module unit tests for `DarwinPageWatch` stub (dummy `WatchHandle` fields are `pub(crate)`).
- `crates/nyxia-os/tests/macos_os_tests.rs` — platform-neutral trait/validation tests plus `#[cfg(target_os = "macos")]` runtime tests.
- `designs/macos-os-layer-plan.md` — this plan.

### Modified
- `crates/nyxia-os/src/lib.rs` — macOS `mod`, re-exports, three `default_*` arms, unsupported-target `compile_error!`.
- `crates/nyxia-os/src/thread.rs` — macOS `pthread_setname_np` branch in `apply_os_thread_name` (and small private helper/constant only if needed); no public API change.

### Explicitly untouched (lane disjointness with #142 and all other lanes)
- `crates/nyxia-os/src/memory.rs`, `linux.rs`, `windows.rs`, `clock.rs`, `watch.rs`, `error.rs`, `sync.rs`, `audio.rs`, `input.rs`, `stubs.rs`
- `crates/nyxia-os/Cargo.toml`, `Cargo.toml`, `Cargo.lock`
- `crates/nyxia-os/tests/os_tests.rs` (existing tests remain; new tests live in the new file)
- `crates/nyxia-hle/**`, `crates/nyxia-d3d12/**`, `crates/nyxia-app/**`, `crates/nyxia-vfs/**`, `crates/nyxia-pack/**`
- Any other worktree/branch, and `main`.

---

## 4. Invariants, transitions, and failure/refusal table

### 4.1 Reservation state transitions
- `mmap(PROT_NONE, MAP_PRIVATE|MAP_ANON)` → reserved/unbacked region (`VirtualRegion`, base aligned to requested alignment, size exact).
- `commit(range, prot)` → `mprotect(prot)` on a host-page-aligned subrange; pages become accessible per `prot`, zero-filled on first touch.
- `protect(range, prot)` → `mprotect(prot)`; does not allocate or release backing.
- `decommit(range)` → `mprotect(PROT_NONE)` then `madvise(MADV_FREE)`; range stays mapped, contents discarded for private anonymous pages; a later `commit` re-commits zero-filled pages.
- `free(region)` → `munmap(base, size)` releasing the whole reservation; partial `munmap` is never performed by `free`.

### 4.2 Refusal/failure modes (all must be observable errors, never silent success)

| Operation | Condition | Result |
|---|---|---|
| `reserve` / `reserve_at` / `reserve_watched` | size 0, size not 64 KiB multiple, alignment non-power-of-two or `< 64 KiB` | `InvalidArgument` |
| same | `size + alignment` overflow | `InvalidArgument` |
| same | host page does not divide validated size/alignment (future >64 KiB page) | `InvalidArgument` |
| `reserve` | `mmap` fails `ENOMEM` | `OutOfMemory` |
| `reserve` | trim `munmap` fails | `Io` |
| `reserve_at` | hint busy, unaligned to `alignment`, or unaligned result | falls back to aligned `reserve`; never overwrites with `MAP_FIXED` |
| `commit` / `protect` / `decommit` | region base/size zero | `InvalidAddress` |
| same | `offset`/`size` not host-page multiple, `size == 0`, `offset + size` overflow | `InvalidArgument` (4 KiB subrange on 16 KiB host rejected; no bytes touched) |
| same | range end beyond `region.size()` | `InvalidAddress` |
| `commit` / `protect` | executable protection denied (`EACCES`/`EPERM`/`ENOTSUP`) | `Unsupported` (no downgrade) |
| `commit` / `protect` / `decommit` | `mprotect` returns `ENOMEM` | `InvalidAddress` |
| same | other OS error | `Io` |
| `decommit` | `madvise(MADV_FREE)` fails after successful `PROT_NONE` | `Io`; range remains inaccessible (documented partial state), callers must not assume zero-fill succeeded |
| `free` | zero base/size | `InvalidAddress` |
| `free` | `munmap` fails | `Io` |
| `HostClock` | `mach_timebase_info` fails or zero numer/denom | fallback `numer = 1, denom = 1`; `frequency_hz >= 1`; never panics |
| `PageWatch` | any method | `Unsupported` |
| thread naming | name contains NUL | `InvalidArgument` (existing behavior in `spawn`/`set_current_name`); otherwise truncate to ≤63 bytes at UTF-8 boundary, OS name best-effort |

---

## 5. Test plan

All tests use synthetic data and assert contracts; no test may treat an OS refusal as success (executable-memory tests below explicitly distinguish accepted OS refusal from OK).

### 5.1 `crates/nyxia-os/tests/macos_os_tests.rs` — platform-neutral (run on Windows, Linux, macOS)

- `page_size_invariants`: `default_memory().page_size()` power of two ≥ 4096; `allocation_granularity() == ALLOCATION_GRANULARITY`; `reserve(0,0)` / non-64-KiB size / alignment `< 64 KiB` / non-power-of-two alignment rejected with `InvalidArgument`.
- `validation_rejects_unaligned_and_oob_subranges`: using `page = mem.page_size()`, unaligned offset (`1`, `page/2` if `page >= 2`) and unaligned size rejected with `InvalidArgument` for `commit`/`protect`/`decommit`; `offset = size` and `page` beyond region rejected with `InvalidAddress`; `size == 0` rejected with `InvalidArgument`.
- `reserve_commit_protect_write_read_decommit_free_roundtrip`: reserve 256 KiB aligned 128 KiB, base alignment check, commit two pages RW, write patterns at page boundaries, protect ReadOnly and read back, reject write would fault (not attempted), decommit and free cleanly.
- `reserve_at_busy_and_unaligned_hint_fall_back`: busy base and `base + 0x1000` unaligned hint both return a distinct 64-KiB-aligned region; free all.
- `clock_monotonic_nanos_across_sleep`: `default_clock().frequency_hz() > 0`; `now_nanos()` non-decreasing and advances after a short sleep (bounded small sleep, no tight timing thresholds beyond `t1 >= t0` and `t1 > t0` after sleeping 5 ms with generous slack).
- `thread_name_neutral_metadata_and_long_name_preserved`: spawn thread with `name: Some("nyxia-os-worker")`, verify `current_thread_name()` and id; `set_current_name` with long ASCII and multi-byte UTF-8 names succeeds, neutral getter returns full untruncated string, NUL name rejected `InvalidArgument`.

### 5.2 `crates/nyxia-os/tests/macos_os_tests.rs` — `#[cfg(target_os = "macos")] mod macos_tests`

- `page_size_matches_sysconf_and_is_host_granular`: `DarwinMemory::new().page_size() == libc::sysconf(_SC_PAGESIZE) as usize`; power of two ≥ 4096. (Do not hard-code 16384: Apple Silicon native reports 16 KiB, while other configurations/ABI layers may report 4 KiB; assert 16 KiB only if `cfg!(all(target_arch = "aarch64", target_os = "macos"))` on the native guest if desired, or leave as sysconf equality plus a conditional sub-page test.)
- `sub_host_page_ranges_rejected_without_corruption`: when `mem.page_size() > 4096`, commit a whole host page RW, write a pattern across it, then assert `protect(offset 0, size 4096, ReadOnly)` and `decommit(offset 4096, size 4096)` (and any non-host-multiple offset/size) return `InvalidArgument`; read back the whole page and assert the pattern is unchanged (proves no silent partial-page rounding/corruption). When page size is 4096, assert a 4096-byte subrange works normally.
- `decommit_discards_private_anon_contents_and_keeps_neighbors`: commit two host pages RW, fill both with distinct patterns, `decommit` page 2 only, re-commit page 2 RW, assert page 2 reads zeros while page 1 retains its pattern; free.
- `reserve_at_hint_does_not_clobber_existing_mapping`: reserve `busy`, call `reserve_at(Some(busy.base()), ...)`, verify fallback distinct base and write/read on both regions; unaligned hint falls back.
- `execute_memory_contract_honest`: reserve/commit RW; call `protect(ExecuteRead)` and `commit(ExecuteReadWrite)` on separate pages. For each: `Ok(())` → verify mapping readable (and writable for ExecuteReadWrite); `Err(OsError::Unsupported(_))` or `Err(OsError::Io(e))` with `EACCES`/`EPERM` → accepted OS refusal; any other error fails. No fake success; never execute arm64 anonymous bytes. On `cfg(target_arch = "x86_64")`, if `ExecuteRead` succeeds, optionally execute the same clean-room x86-64 stub pattern used in `os_tests.rs`.
- `clock_matches_mach_timebase_and_is_monotonic`: `frequency_hz() > 0`; read ticks/nanos before and after a short sleep; `t1 >= t0`, `t1 > t0` after sleep; compare `now_nanos()` against a `u128` rational conversion of the surrounding ticks (bounded by before/after ticks) so `now_nanos` is consistent with `mach_timebase_info`.
- `page_watch_stub_returns_unsupported`: `default_page_watch().register_watch(&region, None)` returns `Err(OsError::Unsupported(_))`; `reserve_watched` returns a valid region with `!is_write_watched()`; free region. In `macos.rs` unit tests, construct a dummy `WatchHandle` (fields `pub(crate)`) and assert `poll_dirty_pages`, `reset_dirty_pages`, and `unregister_watch` all return `Unsupported`.
- `pthread_setname_truncates_safely`: spawn a thread with an 80-byte ASCII name and a name containing multi-byte UTF-8 straddling byte 63; inside the thread, after `apply_os_thread_name` runs (or after `set_current_name`), call `libc::pthread_getname_np(libc::pthread_self(), buf64, 64)` and compare with expected ≤63-byte UTF-8-boundary truncation (exact 63 bytes for ASCII, backed-off boundary for multi-byte). Also verify neutral `current_thread_name()` still returns the full original name.

### 5.3 Compile/run matrix and macOS guest validation

- Local Windows/Linux (author, under lock): new test file compiles with macOS-only module cfg'd out; platform-neutral tests run; existing workspace tests prove no regression. `macos.rs` is not type-checked on Windows/Linux (target-gated), so careful adherence to the `libc` 0.2.191 signatures listed in §1.1 is required.
- macOS guest (coordinator, after branch push; native `aarch64-apple-darwin`):
  - `cargo check -p nyxia-os --locked` and `cargo check -p nyxia-os --all-targets --locked`
  - `cargo test -p nyxia-os --locked` (runs `os_tests.rs`, `macos_os_tests.rs`, and `macos.rs` unit tests); report live pass/fail/skip counts and exact host page size observed.
  - If the guest uses a cross target triple explicitly: `cargo check -p nyxia-os --locked --target aarch64-apple-darwin`.
- No macOS hardware validation is claimed in the author's local Windows run; the PR must record macOS results only from the coordinator's guest run.

---

## 6. Formal-soundness checklist

- [ ] **Arithmetic:** all caller-controlled additions/multiplications checked (`size + align`, `offset + size`, `base + offset`); alignment mask math valid because alignment is a validated power of two; no unchecked wrap in reserve trimming; `u128` used for clock rational math.
- [ ] **Alignment & range safety:** validated 64 KiB size/alignment; base aligned to requested alignment; prefix/suffix host-page multiples; `validate_subrange` called with `self.page_size` for every subrange operation; no partial-page rounding; any 4 KiB request on 16 KiB host rejected before any syscall.
- [ ] **No address clobbering:** `reserve_at` never passes `MAP_FIXED`; advisory hint result re-checked for requested alignment; misaligned result unmapped and replaced by aligned reservation.
- [ ] **Memory safety / FFI:** pointers passed to `mmap`/`mprotect`/`madvise`/`munmap` cover only validated ranges inside the owned mapping; every `unsafe` block has a `// SAFETY:` comment stating the invariant; `MAP_FAILED` checked; no null/zero-length operations reach libc.
- [ ] **Decommit semantics:** uses `PROT_NONE` + `MADV_FREE` (not `MADV_DONTNEED`); zero-fill on re-commit tested; `madvise` failure reported, not swallowed; fork/COW limitation documented.
- [ ] **W^X honesty:** executable `mprotect` denial mapped to `Unsupported`; no RWX→RW/RX downgrade; no fake success; `ExecuteReadWrite` limitations documented; tests accept only Ok or documented denial.
- [ ] **Clock:** `mach_timebase_info` fallback safe; frequency ≥ 1; `now_nanos` rational conversion overflow-safe and consistent with `frequency_hz`; monotonic ticks/nanos; sleeps via `std::thread::sleep`; deprecation warnings suppressed locally, not workspace-wide.
- [ ] **PageWatch:** all four trait methods return `Unsupported`; `reserve_watched` does not claim `write_watch = true`; design notes explain why `mincore`/trap-based options are not a fake implementation.
- [ ] **Thread naming:** ≤63 bytes, NUL-terminated 64-byte buffer, UTF-8 boundary safe, interior NUL sanitized, neutral name unchanged, Linux/Windows blocks unchanged.
- [ ] **cfg discipline:** `macos` module/re-exports/default arms gated `target_os = "macos"`; Windows/Linux code paths unchanged; unsupported targets get clear `compile_error!`; no unused imports/warnings on any platform (test modules cfg-gate macOS-only imports); rustdoc links valid under `RUSTDOCFLAGS="-D warnings"`.
- [ ] **Clean-room/privacy:** no machine paths, session IDs, credentials, title names, raw logs, or non-public material in code, tests, comments, PR text, or this plan; repo-relative paths only; test fixtures synthetic.
- [ ] **Lane disjointness:** only the files in §3 changed; `git diff --name-only` matches the matrix; no overlap with #142 (`nyxia-d3d12`) or HLE/app files.
- [ ] **Verification oracle:** Windows/Linux local gates pass; macOS results come from the guest run; executable-memory test behavior on the guest is recorded explicitly (supported or refused) with no overclaiming.

---

## 7. Follow-ups (explicitly out of scope for #143)

1. **HLE guest 4 KiB page model on 16 KiB hosts:** separate guest page size (4 KiB) from host `page_size()` in `kernel.rs`/`loader.rs`; track 4 KiB commit/protection state; coalesce host protections conservatively (avoid W+X from unioning adjacent guest pages) or isolate executable pages; emulate/defer 4 KiB decommit zeroing without releasing a shared 16 KiB host page. Parameterize existing HLE/app tests that assert 4096/8192 region geometry on 16 KiB hosts.
2. **Executable/JIT memory capability:** add a platform-neutral way to request executable-capable reservations (or a JIT reservation path) so `DarwinMemory` can create `MAP_JIT` mappings where allowed; integrate `pthread_jit_write_protect_np`/`pthread_jit_write_protect_supported_np` with loader/code-patching/execution; add the JIT entitlement to the future macOS app bundle; evaluate native/translated guest code execution (Rosetta vs arm64) requirements.
3. **PageWatch on macOS:** only if dirty-page tracking becomes a requirement; evaluate trap-based `mprotect(PROT_READ)` + `SIGSEGV`/Mach exception handling or a polling `mincore(MINCORE_MODIFIED)` design with explicit reset semantics, host 16 KiB granularity, and safety analysis.
4. **nyxia-app native macOS window/runtime slice:** eframe/glow macOS build and platform feature wiring (not part of `nyxia-os`).

---

## 8. Author local gates (workstation lock protocol)

Run local build/test/doc commands only while holding the workstation `cpu-heavy.lock` atomically (exclusive creation/`mkdir`, released in a `finally` block). No GPU run is required for this pure `nyxia-os` slice (no rendering changes); if the coordinator requests the full workspace gate, run the GPU smoke separately under `heavy.lock`.

Required local commands (Windows author):
1. `cargo fmt --all -- --check` (fix with `cargo fmt --all` only if needed; never format unrelated files).
2. `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps` (PowerShell: set `$env:RUSTDOCFLAGS="-D warnings"` for the command).
3. `cargo check --workspace --all-targets --locked`
4. `cargo test --workspace --locked`
5. `python -I tools/privacy_scan.py --self-test`
6. `python -I tools/privacy_scan.py .` → expect `0 hit(s)`. Because the scanner reads tracked files, stage new files (`git add designs/macos-os-layer-plan.md crates/nyxia-os/src/macos.rs crates/nyxia-os/tests/macos_os_tests.rs`) or otherwise ensure the new files are included before running the scan; do not commit staged files until gates pass.

All commands must pass on Windows without changing existing `nyxia-os` Linux/Windows behavior; macOS-only compilation and runtime tests are validated on the macOS guest by the coordinator after push. Record only live observed results in the PR; never claim macOS test results before the guest run and never pin test counts in `AGENTS.md`/`README.md`.

---

## 9. Public documentation provenance

- POSIX/BSD `mmap`, `mprotect`, `madvise`, `munmap`, `sysconf(_SC_PAGESIZE)`, `mincore` semantics: Apple `sys/mman.h` and man pages, XNU `bsd/kern/kern_mman.c`.
- macOS `MAP_JIT` gating and per-thread JIT write protection: Apple `sys/mman.h` (`MAP_JIT` 0x0800), XNU `mmap` MAP_JIT validation/entitlement check, Apple libpthread `pthread_jit_write_protect_np` / `pthread_jit_write_protect_supported_np`.
- macOS `MADV_DONTNEED` vs `MADV_FREE` behavior: XNU `madvise` switch and `vm_map_behavior_set`/`vm_map_msync` (`VM_SYNC_DEACTIVATE` vs `VM_SYNC_KILLPAGES`).
- `mach_absolute_time`/`mach_timebase_info`: Apple Mach kernel clock API documentation and `libc` crate declarations.
- `pthread_setname_np`/`pthread_getname_np` current-thread naming and `MAXTHREADNAMESIZE = 64`: Apple libpthread source and man page.
- All code and tests for this slice are original clean-room Rust using only the existing `libc` dependency.

## 10. Post-validation revision (macOS guest run)

After the initial implementation (`51e5390`) was validated on the Apple Silicon macOS guest, two corrections were made in a follow-up commit:

- **Decommit semantics:** on the guest, `mprotect(PROT_NONE)` + `madvise(MADV_FREE)` left previously written contents observable after a later commit/read (lazy reclaim), violating the zero-fill contract in §2.2/§4.1/§5.2. Decommit now atomically replaces the validated host-page-aligned subrange with a fresh anonymous `PROT_NONE` mapping via `mmap(addr, size, PROT_NONE, MAP_PRIVATE | MAP_ANON | MAP_FIXED, -1, 0)`. This deterministically zero-fills on the next commit, drops this process's old backing mapping (freed once unaliased), preserves neighboring mappings and the `VirtualRegion` base/size, and leaves the range `PROT_NONE` so later `commit`/`protect` calls (including executable W^X mapping) behave like a fresh reservation. `MAP_FIXED` is used only after `validate_subrange` proves the range lies on host-page boundaries strictly inside the owned reservation; failures return `OsError::Io`. This supersedes the `MADV_FREE` decommit design in §2.2, §4.1, §4.2, §6, and §9; `madvise` is no longer used.
- **Clock FFI:** current `libc` deprecates `mach_timebase_info` (struct and fields) and `mach_absolute_time`, producing warnings. `macos.rs` now declares a private `#[repr(C)] struct MachTimebaseInfo { numer: u32, denom: u32 }` and `unsafe extern "C"` declarations for `mach_timebase_info` and `mach_absolute_time` (provided by Darwin libSystem, linked by default), removing all deprecated `libc` Mach API use with no new dependency. The macOS clock test uses the same local FFI declarations so it compiles warning-free.
- **Tests:** added a macOS runtime test covering decommit with neighbors plus executable protection before and after decommit.
- **Reserve trim failure cleanup:** if either slack `munmap` fails during reservation trimming, the remaining mapped portion of that fresh reservation is released best-effort (`munmap` over the full failed-prefix mapping or the remaining `aligned..raw+total` range after a prefix trim) before returning `OsError::Io`, so a failed reservation is not leaked to the caller. Deterministically forcing a slack `munmap` failure is not feasible without fault injection, so no runtime test was added for this branch.
- **Executable-memory documentation:** `macos.rs` now states explicitly that on Apple Silicon a non-`MAP_JIT` anonymous page may accept `mprotect(PROT_EXEC)` / `ExecuteRead` (`Ok(())`) while first execution can still be killed by code-signing/W^X policy, so `Ok(())` does not guarantee executability without the follow-up `MAP_JIT` capability.
- **CI follow-up:** no macOS CI job is added in this slice (out of scope / hosted runner availability); Apple hardware validation remains coordinator-run for now, and a macOS CI job is a follow-up.
