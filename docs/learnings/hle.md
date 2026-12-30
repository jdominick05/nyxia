# HLE, OS & VFS Learnings

Verified against `main` (`crates/nyxia-hle`, `crates/nyxia-os`, `crates/nyxia-vfs`, `crates/nyxia-pack`). Update this file when loader, threading/TLS/SEH, memory, VFS, or public GDK/COM contract invariants change.

## PE Loader, Exports & Module Resolution

- **Complete missing-import diagnostics.** The PE loader error path reports only the first unresolved import; call `ExportRegistry::find_unresolved` before loading for the full list.
- **`register_fn` silently overwrites (last wins).** Module keys are normalized by `normalize_module_name` (lowercased, trailing `.dll` stripped), so `d3d12_xs` and `d3d12_xs.dll` collide on the same key. Judge overrides by registration order, not spelling.
- **UCRT exports register in two places.** Search both the local `ucrt_fns` table in `kernel.rs` and `ucrt::register_ucrt_exports` (`crates/nyxia-hle/src/ucrt/mod.rs`) before declaring a symbol missing or new.
- **Two different notions of "sibling" DLL.** VFS module resolution searches the importing module's directory, then `search_dirs` in order, then archive root last. Import auditing (`audit.rs`) treats any `.dll` anywhere in the VFS as a bundled sibling matched by basename, so `search_dirs` can shadow a root DLL.
- **`LaunchPlan` totals are asymmetric.** `total_image_footprint`, `total_relocation_count`, TLS-callback counts, and `.pdata` counts cover only the eager closure, while eager/delay import tallies aggregate every discovered module (including delay-load-only ones).
- **No shared synthetic-PE builder.** The import/delay-load/export-capable PE builder lives only in `nyxia-hle` integration tests and cannot be imported from `nyxia-app` (`main.rs` builds a minimal importless PE for its own tests).

## VFS & `.szvd` (`nyxia-vfs` / `nyxia-pack`)

- **`TitleVfs` is read-only.** It exposes only `open`, `read_at`, `stat`, `read_dir`, and `verify` — no write/create/delete. Guest write paths in HLE have no VFS persistence layer until the trait grows one.
- **Reader logic belongs in `nyxia-vfs`.** `SzvdReader` and all `.szvd` decompression live in `nyxia-vfs`; `nyxia-pack` is a thin CLI wrapper.
- **Two independent `.szvd` decompression paths.** `read_at` goes through `read_local_chunk` (`szvd.rs`), while verification uses `verify_one_chunk` (`szvd_pipeline.rs`) with reusable buffers. Caching changes on one path do not affect the other.
- **`VfsError` is not `Clone`.** Its `Io` variant wraps `std::io::Error`; sharing one load failure across concurrent callers requires a cloneable error payload.

## `KernelContext`, Threading, TLS & Exception Dispatch

- **Panics inside `extern "win64"` thunks abort.** They do not unwind into the Rust test harness. Bounds-guard all guest-reachable indexing and slicing inside thunks.
- **Direct thunk calls need `KernelContext::enter`.** `win64_crt_malloc` and VFS-backed iterators return null/failure without an active thread-local context guard.
- **Do not split `ModuleManager` registries.** `KernelContext` owns a plain `ModuleManager` exposed as `&ModuleManager`, while `ModuleManager::boot_from_vfs` takes `&Arc<Self>`. Booting through a standalone `Arc<ModuleManager>` creates split registries because HLE thunks consult `KernelContext`.
- **Thread-local context & worker lifetime.** Worker threads must re-enter `KernelContext::enter`. A timed-out guest worker cannot be killed safely, so never shut down the session while it may still execute guest code.
- **Spawned host threads signaling guest events.** Capture `(Arc<KernelContext>, handle)` at the call site (the `audio_dsp.rs` pattern); `KernelContext::current()` reads the calling thread's stack and returns `None` on a fresh thread.
- **Two distinct TLS guards.** Call guest code inline on the same host thread through `tls_bridge::call_guest`, whose closure holds the guest call and nothing else (anything of ours run in there uses the title's static TLS; debug builds count and report it); use `WorkerContextGuard` when entering `KernelContext` + static TLS on a new worker thread (including Win32 threadpool and GDK task-queue callbacks). Preserve `WorkerContextGuard` drop order so detach notifications run while TLS and kernel guards are still alive.
- **Nested static-TLS continuity.** `call_entry_u64`/`detach_all` enter fresh nested static-TLS guards copying existing `gs:[0x58]` blocks and filling missing slots; continuity depends on one upgradeable outer guard (`enter_upgradeable`) entered pre-load on the same thread.
- **Unexported TLS helpers in `nyxia-app`.** `read_gs_tls_pointer` is `pub(crate)` in `nyxia-hle::tls` (and `nyxia-hle` does not re-export `host_tls_slot_count` / `MAX_STATIC_TLS_SLOTS` at crate root). Code in `nyxia-app` needing `gs:[0x58]` uses inline asm and snapshots host slot 0 on the guest entry worker thread, not the VEH-installing main thread.
- **SEH span registry has no module names.** `RegisteredModuleSpan` stores only `base`, `image_size`, `pdata_ptr`, and `entry_count`; resolve module names through the owning `ModuleManager`.
- **Handler-context lookup must be lock-free.** Public `lookup_module_base_for_pc` falls back to the registry `Mutex` on a miss; VEH/exception handlers must use `lookup_module_base_for_pc_for_exception` (lock-free span slots only) because a suspended thread may hold the mutex.
- **`Win64Context` in `boot_cli.rs` is truncated.** It ends right after `Rip`; never pass it directly to `GetThreadContext`. Allocate a full 16-byte-aligned 1232-byte buffer and reuse the `Rsp`/`Rip` offsets.
- **`RtlPcToFileHeader` returns image base.** It returns `HMODULE`/base (and stores it in `*BaseOfImage`), not a pointer to `IMAGE_FILE_HEADER`, matching Windows semantics.

## Memory & `nyxia-os`

- **Free commit is not a limit everywhere.** `HostSystemMemory` gives total RAM, free RAM and free commit, each `None` where the system has no answer (macOS: all three, so far). On Linux the commit figure is `CommitLimit - Committed_AS`, which the kernel only enforces with `vm.overcommit_memory = 2`: do not act on it as a limit otherwise.
- **`HostMemory::page_size()` vs guest allocation granularity.** `nyxia-hle` currently uses `self.memory.page_size()` as `GuestAllocation.page_size`. On a 16 KiB-page host, commit/protect/query coalesce four 4 KiB guest pages unless decoupled.
- **`GuestAllocation` commit state uses a `BTreeMap` run-length map.** `runs: BTreeMap<usize, PageState>` maintains strict invariants: empty iff `page_count == 0`, key `0` always present when non-empty, all keys `< page_count`, and no adjacent equal `PageState` runs.
- **Containment scans in `kernel.rs`.** `MEM_DECOMMIT` uses `guard.find_containing(addr, size)` (which uses `allocations.range(..=addr).next_back()`), while other paths index `allocations` directly; search `allocations.` rather than single-line `.values().find`.
- **`PageWatch` platform support & subrange take.** Windows uses `MEM_WRITE_WATCH` + `GetWriteWatch` / `ResetWriteWatch`; Linux uses per-watch `userfaultfd` (`UFFD_USER_MODE_ONLY`, `UFFD_FEATURE_WP_ASYNC` + `UFFD_FEATURE_WP_UNPOPULATED`) + `/proc/self/pagemap` `PAGEMAP_SCAN` (`PM_SCAN_WP_MATCHING | PM_SCAN_CHECK_WPASYNC`), requiring **Linux kernel `>= 6.7`** (with `CONFIG_USERFAULTFD` and arch WP support) and returning `OsError::Unsupported` at registration when unavailable so callers fall back to hashing; macOS stays `OsError::Unsupported`. On Linux, `reserve_watched` does not hold a `userfaultfd`—the descriptor belongs to the watch entry, and scan failures or short `walk_end` walks conservatively report the entire requested range as written. Callers inspecting part of a watched region must use `PageWatch::poll_dirty_pages_in_range(..., true)` instead of resetting the whole region. `nyxia-app` wires `OsDirtyPageTracker` into `nyxia-d3d12` shadow uploads; `GuestVaSync` UMA buffers use 4 KiB chunk diffing instead.
- **`SignedLibraryLoader` containment and Windows verification.** `nyxia-os::library` keeps all OS dynamic-library and Authenticode calls (`WinVerifyTrust`, `WTHelper*`, `CertGetNameStringW`, `LoadLibraryExW`) inside `nyxia-os`. Paths must be absolute and canonicalize directly inside `allowed_dir`; Windows holds a `FILE_SHARE_READ` handle across `WinVerifyTrust` and `LoadLibraryExW(..., LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32)` (stripping `\\?\` for standard-length paths) and checks `O` (falling back to `CN` only if `O` is absent). Linux and macOS return `LibraryLoadError::UnsupportedPlatform` after path validation.
- **Windows `PlaceholderReservation` 64 KiB view & `VirtualProtect` invariants.** On Windows, `MapViewOfFile3` views cannot be partially unmapped without tearing down the entire view, and `VirtualProtect` fails with `ERROR_INVALID_ADDRESS` across adjacent views or private placeholder blocks. `WindowsMemory` therefore enforces `len == ALLOCATION_GRANULARITY` (64 KiB) for every entry in `mapped_views` and `private_blocks`, skips identical 64 KiB slots in `map_physical_runs`, and chunks `VirtualProtect` at 64 KiB boundaries (with reverse rollback on failure) under the `placeholders` mutex. On Unix, `map_physical_runs` only pre-unmaps uncovered gaps so `mmap(MAP_FIXED)` replaces covered pages atomically in-place.
- **Tracing allocation & budget discipline.** `record_hle_call` takes an owned `String`, so guard `format!(...)` with `hle_trace_stderr_enabled()` (or `should_trace_capped(category)`). Prefer dedicated `HleTraceCategory` variants over `HighFrequency` so high-volume traces do not starve rare diagnostics (`HLE_CAPPED_TRACE_LIMIT = 32` per category).

## Public GDK, Audio, Input & Networking Contracts

- **Canonical docs URLs (avoid guessed paths that 404):**
  - GDK system/XError/XMem: `https://docs.xbox.com/reference/system/<area>/functions/<function>` (e.g. `xmem/functions/`; guessed `learn.microsoft.com` XError URLs 404).
  - `XSystemDeviceType` (`uint32`): `Unknown=0`, `Pc=1`, `XboxOne=2`, `XboxOneS=3`, `XboxOneX=4`, `XboxOneXDevkit=5`, `ScarlettLockhart=6` (Series S), `ScarlettAnaconda=7` (Series X), `ScarlettDevkit=8` (under `learn.microsoft.com/en-us/gaming/gdk/docs/reference/system/xsystem/enums/`).
  - DirectStorage (`dstorage_xs.h`): reproduce/verify struct layouts on `docs.xbox.com` (raw header is absent from `microsoft/DirectStorage`).
  - Xbox audio: `https://docs.xbox.com/reference/audio/<area>/{structs,functions,enums}/` (later enum flag values may be omitted there — flag any unverifiable bit constants explicitly).
  - `IGameInput`: `https://learn.microsoft.com/en-us/gaming/gdk/docs/reference/input/gameinput/{interfaces,deprecated/interfaces}/igameinput/methods/igameinput_<method>` (`_content/ggdc/...` paths 404).
  - `XNetworking`: `https://docs.xbox.com/reference/networking/xnetworking/{functions,structs,enums}/` (internal `QueryApiImpl` provider GUIDs and vtable order are undocumented there; pin them from the governing contract in tests).
- **XMem NULL `PageArray` means decommit/unmap.** For `XMemMapPhysicalPages`/`Scatter` (and NULL PFN entries in Scatter), NULL unmaps/decommits rather than commits.
- **`XMemVirtualAlloc` arity casts in tests.** Integration tests in `sync_diag_tests.rs`, `ucrt_and_gamecore_tests.rs`, and `xmem_hooks_tests.rs` transmute the resolved export to explicit `extern "win64"` fn types; update every cast if changing thunk arity.
- **XAudio2 struct packing.** `XAUDIO2_PERFORMANCE_DATA` is 64 bytes under both `repr(C)` and `packed(1)` (2 `u64` + 12 `u32`, last field at offset 60); only `XAUDIO2_BUFFER` (44 B) and `XAUDIO2_VOICE_STATE` (20 B) shrink under `packed(1)`.
- **`IAcpHal` is not XAPU-shaped.** Public `GetNumMessages` returns `UINT32` with no out-pointer, `PopMessage` returns `bool`, and `SubmitCommand` takes a `UINT64` ID plus an `APU_ADDRESS` notification.
- **Shared COM constants.** `IID_IUNKNOWN` and `E_NOTIMPL` live in `dstorage.rs`, not `gdk.rs`. Compare GUIDs using raw mixed-endian `[u8; 16]` bytes, not formatted strings.
