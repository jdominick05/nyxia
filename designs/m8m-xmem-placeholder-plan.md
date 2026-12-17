# M8M Plan - XMemVirtualAlloc public 5-arg ABI and placeholder reservations (issue #152)

## 1. Context and live boundary

Clean `main` (`5a5e817`) reaches the Xbox-origin D3D12 setup path in the local scratch
`--boot-probe --stage entry --timeout-ms 15000 --trace-hle --trace-d3d12 --verbose`
probe:

- Xbox-origin device creation, queue/fence/allocator creation, and repeated
  `CreateCommandListX`/close pairs succeed.
- Device slot 78 `SetFrameIntervalX` succeeds; slot 79 `ScheduleFrameEventX` succeeds
  twice; slot 15 `GetDescriptorHandleIncrementSize(ty=0)` returns `32`.
- `XMemVirtualAlloc` is then called with `MEM_RESERVE | MEM_RESERVE_PLACEHOLDER`
  (`0x42000`) in the allocation-type word, a nonzero XMemFlags word in the fourth
  argument position, and a non-null 64 KiB-aligned result.
- The same guest thread immediately hits its own `BREAKPOINT` (`0x80000003`); zero
  host/external VEH faults and zero guest `ACCESS_VIOLATION` are observed.
- No further *traced* HLE call appears. `VirtualFree` is currently not traced, so an
  untraced `VirtualFree` (for example placeholder split) cannot be ruled out from the
  current trace.

This slice is deliberately limited to the XMem/XMem-adjacent virtual-memory contract.
It does not change D3D12, Gantry, app CLI, or title-specific behavior.

## 2. Clean-room sources

Only public specifications, public SDK headers, public Microsoft documentation, and
this repository's source are used:

- Microsoft GDK documentation, "Working with the Microsoft GDK Game OS memory manager":
  `XMemVirtualAlloc` replaces `VirtualAlloc` calls with a new `XMemFlags` field; its
  parameters/calling convention closely match `VirtualAlloc` plus that field. The
  public `XMemMapPhysicalPages` example calls it with five arguments:
  `(lpAddress, dwSize, allocationType, xmemFlags, pageProtection)`.
- Microsoft Learn `VirtualAlloc2`: `MEM_RESERVE_PLACEHOLDER` (`0x00040000`), created
  with `MEM_RESERVE | MEM_RESERVE_PLACEHOLDER` and `PAGE_NOACCESS`;
  `MEM_REPLACE_PLACEHOLDER` (`0x00004000`) replaces a placeholder with a normal private
  allocation (exact base/size match); `MEM_64K_PAGES` (`0x20400000` =
  `MEM_LARGE_PAGES | MEM_PHYSICAL`); `MEM_PHYSICAL` (`0x00400000`).
- Microsoft Learn `VirtualFree`: `MEM_RELEASE` (`0x8000`), `MEM_DECOMMIT` (`0x4000`);
  additional flags with `MEM_RELEASE`: `MEM_COALESCE_PLACEHOLDERS` (`0x00000001`) and
  `MEM_PRESERVE_PLACEHOLDER` (`0x00000002`). `MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER`
  splits a placeholder into two placeholders; `MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS`
  coalesces adjacent placeholders when base/size exactly cover them;
  `MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER` also frees a replaced allocation back to a
  placeholder.
- Public Windows SDK `WinNT.h` constants:
  `MEM_RESERVE_PLACEHOLDER 0x00040000`, `MEM_REPLACE_PLACEHOLDER 0x00004000`,
  `MEM_PRESERVE_PLACEHOLDER 0x00000002`, `MEM_COALESCE_PLACEHOLDERS 0x00000001`,
  `MEM_PHYSICAL 0x00400000`, `MEM_LARGE_PAGES 0x20000000`, `MEM_64K_PAGES 0x20400000`,
  `MEM_4MB_PAGES 0x80000000`, `PAGE_GRAPHICS_*` GPU protection bits.
- Repository sources: `crates/nyxia-hle/src/kernel.rs`,
  `crates/nyxia-hle/src/gamecore.rs`, and the existing XMem/Win32 HLE tests.

No implementation details are taken from external emulators, private runtimes, or
title data. Synthetic tests use only synthetic values.

## 3. Design

### 3.1 `XMemVirtualAlloc` public Win64 ABI

Change the registered thunk to the five-argument public convention:

```rust
unsafe extern "win64" fn win64_xmem_virtual_alloc(
    lp_address: *mut c_void,
    dw_size: usize,
    fl_allocation_type: u32,
    xmem_flags: u64,
    fl_protect: u32,
) -> *mut c_void
```

- Win64 argument mapping: `rcx = lp_address`, `rdx = dw_size`,
  `r8d = fl_allocation_type`, `r9 = xmem_flags`, fifth word on the stack
  `[rsp+0x28] = fl_protect`.
- `xmem_flags` is opaque to this slice: preserve it for tracing/recording and never pass
  it to protection normalization. Nonzero console/opaque bits are accepted (the live
  guest uses nonzero words); upper tag bits are not rejected. No behavior is invented
  for undocumented flag bits.
- `fl_protect` is the real page protection word and is normalized by
  `normalize_xmem_protect` (which already maps GPU/console protection bits to host page
  protection when committing). Protection validation/normalization only uses the real
  fifth argument.
- `fl_allocation_type` retains public allocation bits:
  - `MEM_RESERVE` / `MEM_COMMIT` drive reserve/commit.
  - `MEM_RESERVE_PLACEHOLDER` routes to placeholder reservation.
  - `MEM_REPLACE_PLACEHOLDER` routes to placeholder replacement.
  - Console/page-size hint bits (`MEM_64K_PAGES` / `MEM_LARGE_PAGES` / `MEM_PHYSICAL`,
    and existing console-only high bits) are accepted and stripped before host
    reserve/commit, matching existing host-backing policy. They are not forwarded as
    host flags that could fail.
- Trace format becomes privacy-safe and separates the fields:
  `XMemVirtualAlloc(addr=0x..., size=0x..., type=0x..., flags=0x..., prot=0x...) -> ...`.
  Numeric values only; never emit guest pointers beyond the call's own numeric
  arguments/return in the existing HLE trace stream. Trace is bounded by the existing
  `HleTraceCategory::Xmem` cap where applicable.
- Failure behavior: zero size, invalid placeholder combination, unavailable
  replacement target, or host failure returns null and sets a Win32 error consistent
  with existing `virtual_alloc` behavior (`ERROR_INVALID_PARAMETER` for malformed
  arguments, `ERROR_INVALID_ADDRESS` for bad replacement address, `ERROR_NOT_ENOUGH_MEMORY`
  for host reservation/commit failure). No allocation is leaked on failure.

### 3.2 Virtual-memory state with host reservations and placeholder pieces

Extend the kernel virtual-memory bookkeeping so one host reservation can be split into
multiple adjacent guest-visible pieces while the host reservation is freed exactly once:

```rust
struct HostReservation {
    region: VirtualRegion, // original host reservation (base/size/write_watch)
    piece_count: usize,    // live guest allocation pieces referencing this reservation
}

struct GuestAllocation {
    region: VirtualRegion, // descriptor slice for this piece (base = piece base, size = piece size)
    reservation_base: usize,
    is_placeholder: bool,
    was_placeholder: bool, // true after MEM_REPLACE_PLACEHOLDER; permits free-back-to-placeholder
    xmem_flags: u64,       // opaque flags recorded for tracing/lifecycle completeness
    page_count: usize,
    committed_bits: Vec<u64>,
    page_protections: Vec<u32>,
    page_size: usize,
}

struct VirtualMemoryState {
    allocations: HashMap<usize, GuestAllocation>, // keyed by piece base
    reservations: HashMap<usize, HostReservation>, // keyed by original host base
}
```

Rules:

1. All existing `allocations` accesses go through one `Mutex<VirtualMemoryState>`; poison
   recovery stays `unwrap_or_else(|p| p.into_inner())`.
2. Every allocation has an existing `HostReservation` keyed by `reservation_base`.
   `piece_count == number of allocations whose reservation_base equals that key`.
3. Plain reserve/reserve+commit creates one `HostReservation` (`piece_count=1`) and one
   `GuestAllocation`. Existing `VirtualAlloc` and `XMemVirtualAlloc` paths share this
   helper.
4. Splitting one placeholder piece inserts two pieces with the same `reservation_base`
   and increments `piece_count` by 1.
5. Coalescing N >= 2 adjacent placeholder pieces removes the N pieces, inserts one
   combined piece with the same `reservation_base`, and decreases `piece_count` by
   `N - 1`. Cross-reservation coalesce is rejected with `false`/`ERROR_INVALID_ADDRESS`
   rather than faking merged host semantics (a documented limitation for this slice;
   same-reservation split/coalesce is fully supported).
6. Releasing one piece removes it and decrements `piece_count`; when `piece_count`
   reaches 0, the original `HostReservation.region` is freed via `HostMemory::free`
   and the reservation record is removed. A failed host free leaves the error reported
   and does not attempt a second free.
7. `Drop for KernelContext` takes all reservations and frees each unique original
   `HostReservation.region` exactly once; it does not free per-piece descriptors.
8. `allocation_count()` continues to report the number of live guest allocation pieces.
9. `query_virtual_region` / `query_virtual_allocation` report each piece's own base/size;
   `committed` and `protection` come from that piece's page bitset/protection array.
10. `virtual_protect` and `virtual_alloc` commit-inside-reservation operate on the piece
    containing the address; the host `commit`/`decommit`/`protect` call receives the
    existing piece `VirtualRegion` descriptor with checked offsets inside that piece.
    Host reservation ownership remains with the original `HostReservation`.

### 3.3 Placeholder reserve (`XMemVirtualAlloc`)

When `fl_allocation_type & MEM_RESERVE_PLACEHOLDER != 0`:

- Require `(fl_allocation_type & MEM_RESERVE) != 0` and `(fl_allocation_type & MEM_COMMIT) == 0`.
  Otherwise return null with `ERROR_INVALID_PARAMETER`.
- Reserve a host range through the normal `reserve_at` path using aligned size (64 KiB
  allocation granularity, existing alignment helper). Base is returned 64 KiB aligned.
- Track the allocation with `is_placeholder = true`, `was_placeholder = false`, no
  committed pages, `page_protections = PAGE_NOACCESS`, and normalized storage of the
  real `protect` word as `PAGE_NOACCESS` for placeholder state (public contract requires
  `PAGE_NOACCESS`; placeholder pages are uncommitted).
- Store opaque `xmem_flags` on the allocation for trace/inspection.
- Return base; set last error `ERROR_SUCCESS`.

### 3.4 Placeholder replacement (`XMemVirtualAlloc` with `MEM_REPLACE_PLACEHOLDER`)

When `fl_allocation_type & MEM_REPLACE_PLACEHOLDER != 0`:

- Require non-null `lp_address`; exact match of an existing placeholder piece's base and
  guest-visible size (`lp_address == piece.base && dw_size == piece.size`). Otherwise
  return null with `ERROR_INVALID_ADDRESS` (or `ERROR_INVALID_PARAMETER` for null base).
- Replace the placeholder piece in place:
  - clear `is_placeholder`, set `was_placeholder = true`;
  - if `MEM_COMMIT` is present, commit all pages of the piece with normalized real
    `fl_protect`; else keep pages uncommitted (`PAGE_NOACCESS`);
  - retain the same `HostReservation` and `reservation_base`/key/base/size;
  - record `xmem_flags`;
  - return base and set `ERROR_SUCCESS`.
- Placeholders themselves cannot be committed through a plain `MEM_COMMIT` call or
  `XMemMapPhysicalPages`; those paths reject placeholder pieces with
  `ERROR_INVALID_ADDRESS`/null until replaced, matching the public placeholder state
  model. A replaced piece becomes a normal reserved/committed allocation and can be
  committed/mapped through the existing physical-page mapping path.

### 3.5 `VirtualFree` placeholder support

Add bounded stderr HLE trace in `abi::win64_virtual_free`:
`VirtualFree(addr=0x..., size=0x..., type=0x...) -> <result>` when trace is enabled
(no allocation/formatting when disabled; privacy-safe numeric fields only).

Extend `KernelContext::virtual_free`:

- `free_type == MEM_RELEASE` (`0x8000`):
  - require `size == 0`; find exact allocation at `addr`;
  - remove piece, decrement reservation/piece_count, free host reservation when last
    piece is gone; set `ERROR_SUCCESS` / `TRUE`.
  - invalid addr/size -> `ERROR_INVALID_PARAMETER` or `ERROR_INVALID_ADDRESS` / `FALSE`.
- `free_type == (MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER)` (`0x8002`):
  - if `addr` is a placeholder piece and `size > 0` and `size < allocation.size` and
    `size` is a multiple of `ALLOCATION_GRANULARITY` (`64 KiB`), split that piece into:
    - lower piece `[addr, addr + size)` (same base, placeholder),
    - upper piece `[addr + size, allocation end)` (new base, placeholder),
    with both pieces sharing the original `reservation_base`, uncommitted/PAGE_NOACCESS,
    and increment `piece_count` by 1. Return `TRUE`.
  - if `size == 0` and target is a replaced allocation with `was_placeholder == true`,
    decommit any committed pages and return the piece to placeholder state
    (`is_placeholder = true`, uncommitted/PAGE_NOACCESS). Return `TRUE`.
  - otherwise `FALSE` with `ERROR_INVALID_PARAMETER` (or `ERROR_INVALID_ADDRESS`).
- `free_type == (MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS)` (`0x8001`):
  - `addr` must be the base of the first placeholder piece and `size > 0`;
  - find all live placeholder pieces sharing the same `reservation_base` that are
    contiguous, starting at `addr`, and whose total size is exactly `size`; require at
    least 2 pieces;
  - remove the N pieces, update `piece_count -= N - 1`, insert one placeholder piece at
    `addr` with `size` (same uncommitted/PAGE_NOACCESS state); return `TRUE`.
  - wrong range, non-placeholder piece, non-contiguous pieces, or cross-reservation
    adjacency -> `FALSE` with `ERROR_INVALID_ADDRESS`/`ERROR_INVALID_PARAMETER` and no
    mutation.
- `free_type == MEM_DECOMMIT` (`0x4000`): existing decommit semantics on the piece
  containing the range; placeholder pieces are already uncommitted so decommit succeeds
  without host mutation.
- Any other `free_type` -> `FALSE`, `ERROR_INVALID_PARAMETER` (unchanged).
- All split/coalesce validation happens before mutating state so a rejected call leaves
  the allocation map, page bitsets/protections, and host reservations untouched.

### 3.6 `XMemMapPhysicalPages` / `XMemMapPhysicalPagesScatter` interaction

- Existing mapping paths call `ctx.virtual_free(..., MEM_DECOMMIT)` then
  `ctx.virtual_alloc(addr, size, MEM_COMMIT, PAGE_READWRITE)`.
- After a placeholder is replaced, that path finds the replaced piece, checks the range
  fits the piece, and commits through the host `HostMemory` on the piece descriptor;
  pages become committed and writable as today.
- After placeholder split, mapping targets inside a still-placeholder piece are rejected
  by `virtual_alloc` (`ERROR_INVALID_ADDRESS` / null) rather than committing a private
  pager-backed range implicitly.
- No changes to physical page ID allocation/freeing or mapping tracking maps.

### 3.7 Out of scope for this slice

- `XMemVirtualQuery` ABI/struct layout and other XMem APIs are not changed here; only
  the direct `KernelContext` query helpers are used by synthetic tests. If the live
  boundary reaches `XMemVirtualQuery`, record it as the next boundary for a follow-up
  slice rather than expanding this PR.
- D3D12, GPU execution, and app CLI flags are untouched.
- No title data, raw logs, paths, or machine-specific values enter code, tests, plan,
  issue, or PR text.

## 4. File-touch matrix

| File | Changes |
|---|---|
| `crates/nyxia-hle/src/kernel.rs` | Add `MEM_RESERVE_PLACEHOLDER`, `MEM_REPLACE_PLACEHOLDER`, `MEM_PRESERVE_PLACEHOLDER`, `MEM_COALESCE_PLACEHOLDERS`, `MEM_PHYSICAL`, `MEM_64K_PAGES` constants; refactor allocation tracking to `VirtualMemoryState` with `HostReservation` + piece `GuestAllocation`; preserve one-free ownership in `Drop`; add placeholder-aware allocate/commit/replace/split/coalesce/release helpers; update `query_virtual_region`/`query_virtual_allocation`/`virtual_protect`/`virtual_alloc`/`virtual_free`; add bounded `VirtualFree` trace in `win64_virtual_free`. |
| `crates/nyxia-hle/src/gamecore.rs` | Change `win64_xmem_virtual_alloc` to five-arg public ABI (`xmem_flags: u64`, `fl_protect: u32`); preserve allocation/type bits correctly; route placeholder reserve/replace to kernel helpers; use real `protect` in `normalize_xmem_protect`; update trace format with separate `flags`/`prot` fields; leave `XMemVirtualQuery` behavior untouched. |
| `crates/nyxia-hle/tests/ucrt_and_gamecore_tests.rs` | Update all `XMemVirtualAlloc` function-pointer types/calls to 5 args; add synthetic tests for ABI separation, placeholder reserve/split/coalesce/replace, mapping into replaced piece, invalid inputs/unchanged state, final-piece free. |
| `crates/nyxia-hle/tests/sync_diag_tests.rs` | Update 5-arg `XMemVirtualAlloc` trampoline/calls and expected trace lines; add synthetic trace assertion for `VirtualFree` and separate `flags`/`prot` fields, maintaining trace-cap/stderr behavior tests. |
| `crates/nyxia-hle/tests/win32_tail_tests.rs` (only if it calls `XMemVirtualAlloc` directly) | Update any 4-arg transmute if present; otherwise no change. |
| `designs/m8m-xmem-placeholder-plan.md` | This plan plus a short privacy-safe addendum with the post-change live probe boundary and gate results. |

No files under `crates/nyxia-d3d12`, `crates/nyxia-app`, upstream Gantry checkouts, or
the local user-supplied title-image directory are modified or committed.

## 5. Invariants and failure modes

- **I1 - ABI soundness:** `XMemVirtualAlloc` calls from guest Win64 code carry five
  arguments; `xmem_flags` (RCX/RDX/R8/R9/stack order: fourth register argument) never
  influences page protection; the fifth stack word is the only protection input. Rust
  `extern "win64"` function signature matches the registered export address.
- **I2 - Ownership:** Each `HostReservation.region` is freed by `HostMemory::free`
  exactly once: either when its last piece is released/freed or in `KernelContext::drop`.
  No per-piece descriptor is ever passed to `HostMemory::free`. A rejected
  split/coalesce/replace/free does not change ownership counts.
- **I3 - Map invariants:** Every `GuestAllocation.reservation_base` exists in
  `reservations`; `reservations[base].piece_count` equals the count of allocations with
  that reservation base; piece ranges are contiguous/non-overlapping within a
  reservation; all ranges fit the original reservation base+size.
- **I4 - Placeholder semantics:** Placeholders start reserved/uncommitted/PAGE_NOACCESS;
  commit/map into a placeholder piece is rejected; replace requires exact base+size;
  split requires 64 KiB multiple strictly inside piece; coalesce requires exact
  contiguous multi-piece range in one reservation.
- **I5 - Integer/pointer safety:** All address + size arithmetic uses checked/saturating
  helpers; page-index math uses validated offsets; guest pointers are never dereferenced
  outside caller-guaranteed structures; no `unwrap`/slice indexing/unchecked arithmetic
  can panic across a Win64 COM/FFI thunk; locks recover from poisoning.
- **I6 - Error/last-error consistency:** Invalid arguments return null/false and set a
  deterministic error (`ERROR_INVALID_PARAMETER` for malformed combinations/alignment,
  `ERROR_INVALID_ADDRESS` for wrong target, `ERROR_NOT_ENOUGH_MEMORY` for host reserve/
  commit failure); success sets `ERROR_SUCCESS` where existing code does.
- **I7 - Trace discipline:** `VirtualFree` and `XMemVirtualAlloc` trace only when trace
  is enabled, are bounded by existing category caps/one line per call, contain only
  public API names and numeric values, and never allocate or touch locks when disabled
  beyond existing checks.
- **I8 - Cross-platform:** Only public `nyxia-hle`/`nyxia-os` APIs are used; tests compile
  and pass on Windows and Linux verification floors. No Win32-only types leak into
  portable code.

## 6. Formal soundness checklist

- [ ] Five-arg ABI verified by compiling and calling through a synthetic 5-argument
      function pointer; a flags word that would normalize to executable protection if
      treated as protection does not alter the committed protection requested by the
      fifth argument.
- [ ] Placeholder constants match public `WinNT.h` values exactly (`0x40000`, `0x4000`,
      `0x2`, `0x1`, `0x20400000`, `0x400000`, `0x10000000`, `0x20000000`).
- [ ] Ownership proof by construction: split increments, coalesce subtracts N-1, release
      subtracts 1, monotonic `piece_count` equals allocation count per reservation;
      last-piece release frees original host region once; Drop frees every remaining
      reservation once; synthetic test exercises split->coalesce->release and verifies
      `allocation_count` states.
- [ ] No state mutation on invalid split/coalesce/replace; tests assert unchanged
      queries/allocation counts after each rejection.
- [ ] Placeholder cannot be committed/mapped before replace; replaced piece can map a
      physical page and write/read; test asserts query state before and after.
- [ ] Trace output format changes are covered by trace tests; disabled trace remains
      empty; XMem cap behavior unchanged.
- [ ] `cargo fmt --all -- --check`, docs with `RUSTDOCFLAGS=-D warnings`, check all
      targets, workspace tests, release smoke with validation under locks, privacy
      self-test and scan all pass. Live scratch probe summary privacy-safe.

## 7. Test matrix (synthetic only)

1. **5-arg ABI separation:** reserve+commit via five-arg `XMemVirtualAlloc` with a
   non-protection `xmem_flags` word (e.g. `0x21`) and explicit real protection
   (`PAGE_READONLY` or `PAGE_READWRITE`); query `KernelContext` protection/state and
   verify the protection matches the fifth argument, not the flags word. Also verify
   `PAGE_NOACCESS` / GPU-bit normalization on the real protection argument.
2. **Reserve-only 5-arg call:** reserve with `MEM_RESERVE`, nonzero `xmem_flags`, real
   `PAGE_NOACCESS`; verify non-null 64 KiB-aligned, state `MEM_RESERVE`, uncommitted.
3. **Placeholder reserve:** `type = MEM_RESERVE | MEM_RESERVE_PLACEHOLDER`, real
   protection `PAGE_NOACCESS`, nonzero opaque flags; verify aligned non-null, allocation
   count 1, query state `MEM_RESERVE`, protection `PAGE_NOACCESS`; reject
   `MEM_RESERVE_PLACEHOLDER` without `MEM_RESERVE`, with `MEM_COMMIT`, or with size 0.
4. **Placeholder split:** create placeholder of 4 x 64 KiB; split into 64 KiB + 192 KiB
   with `VirtualFree(base, 64 KiB, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER)`; verify both
   pieces query with correct base/size/state; split the remainder into 64 + 128; verify
   allocation count 3; reject non-multiple/zero/out-of-range/wrong-base splits without
   changing state.
5. **Coalesce:** coalesce first two 64 KiB pieces with exact combined range using
   `MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS`; verify one 128 KiB piece + one 128 KiB
   piece and allocation count 2; reject wrong range or single piece without mutation.
6. **Replace placeholder:** replace a 64 KiB placeholder piece with
   `MEM_RESERVE | MEM_REPLACE_PLACEHOLDER | MEM_64K_PAGES` and explicit protection;
   verify return equals base, query state is non-placeholder reserved/committed per
   type, wrong address/size rejects without mutation; then `XMemAllocatePhysicalPages`
   + `XMemMapPhysicalPages` into the replaced piece commits/writes/reads successfully.
7. **Placeholder mapping rejection:** `XMemMapPhysicalPages` into an unreplaced
   placeholder returns null and leaves state unchanged.
8. **Release/final free:** release all pieces with `VirtualFree(base, 0, MEM_RELEASE)`;
   verify per-piece removal and final `allocation_count == 0`, then create a new
   allocation to verify host memory remains usable; verify invalid release sizes/addresses
   fail.
9. **VirtualFree trace:** with tracing enabled, assert `VirtualFree(addr=..., size=...,
   type=...) -> <result>` appears for split and release; disabled trace leaves ring
   empty; ensure expected lines match existing sync trace patterns.
10. **XMem trace fields:** assert `XMemVirtualAlloc` trace shows separate `flags` and
    `prot` values, successful/failure lines, and XMem trace cap behavior unchanged.

## 8. Verification gate and live probe

All Cargo commands run under the repository-standard `cpu-heavy.lock` with the MSVC
toolchain and the shared Nyxia `CARGO_TARGET_DIR`; GPU smoke/probe runs under
`heavy.lock` with `VK_LOADER_LAYERS_DISABLE=~implicit~` and one GPU process at a time.
Locks are released in `finally`.

Commands:

```powershell
cargo fmt --all -- --check
$env:RUSTDOCFLAGS = '-D warnings'; cargo doc --workspace --no-deps
cargo check --workspace --all-targets
cargo test --workspace
cargo build --release -p nyxia-app --locked
# under heavy.lock:
nyxia-app.exe --smoke --device 0 --validation
python -I tools/privacy_scan.py --self-test
python -I tools/privacy_scan.py .
```

For the live scratch probe, launch the debug `nyxia-app.exe` via .NET
`ProcessStartInfo` with redirected stdout/stderr and `CreateNoWindow=True`, using the
local user-supplied scratch image only for this probe; write raw logs only under the
OS temp directory with a `nyxia-` prefix. Summarize privacy-safe results only:

- exit code/timeout elapsed;
- whether guest passed the previous `BREAKPOINT` or still hits it;
- new trace sequence around VirtualFree/XMemVirtualAlloc (API names/status counts only,
  no raw logs/addresses/paths/title identifiers);
- VEH guest fault/breakpoint counts and zero host/external fault check.

**Decision branches after implementation:**

- **Branch A (expected):** the guest calls the previously untraced placeholder split
  path and advances past the breakpoint; record the next traced HLE/D3D12 boundary for a
  follow-up slice. If the next boundary is another placeholder operation covered here
  (replace/map/free), verify the trace/result proves support; if it is
  `XMemVirtualQuery` or another API, record it as next boundary without expanding scope.
- **Branch B:** if the guest still hits `BREAKPOINT` after the correct 5-arg ABI and
  placeholder split/replace, capture whether `VirtualFree` was invoked and its result,
  and report the exact privacy-safe observed call sequence. Do not invent undocumented
  XMemFlags semantics or title behavior; open a follow-up diagnostic slice if needed.

## 9. Privacy-safe PR evidence lines

PR body will include `Closes #152` and the repository's required evidence lines:

- `Demo:` local scratch `--boot-probe --stage entry` summary (privacy-safe: exit/status,
  fault counts, whether boundary advanced)
- `Visual:` N/A (no rendering/GUI changes)
- `Reuses:` existing HLE trace/cap infrastructure, HostMemory reserve/commit/free,
  kernel query helpers, and synthetic test harness
- `Removes:` no requirements

No title names, archive names, raw logs, addresses, machine paths, or session IDs in the
plan, issue comments, commit messages, or PR body.

## 10. Post-implementation addendum (privacy-safe)

**Local verification gate (branch `fix/152-xmem-placeholder`):**

- `cargo fmt --all -- --check`: PASS
- `RUSTDOCFLAGS=-D warnings cargo doc --workspace --no-deps`: PASS
- `cargo check --workspace --all-targets`: PASS
- `cargo test --workspace`: PASS (including the new synthetic 5-arg ABI and
  placeholder reserve/split/coalesce/replace/map/free tests and VirtualFree trace
  assertions)
- `nyxia-app --smoke --device 0 --validation` (release build under `heavy.lock` with
  `VK_LOADER_LAYERS_DISABLE=~implicit~`): PASS, `validation_errors=0`
- `python -I tools/privacy_scan.py --self-test`: PASS
- `python -I tools/privacy_scan.py .`: RESULT PASS, 0 hits

**Post-change local scratch probe (debug build under `heavy.lock`, raw logs only under
`%TEMP%\nyxia-*`):**

- The guest no longer stops at the prior post-`XMemVirtualAlloc` `BREAKPOINT`.
- The probe now shows 5-arg `XMemVirtualAlloc` reserve with separate `flags`/`prot`
  trace fields, four accepted `VirtualFree(MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER)`
  placeholder splits, five accepted `XMemVirtualAlloc(MEM_REPLACE_PLACEHOLDER)` piece
  replacements, one `XMemAllocatePhysicalPages`, and five accepted
  `XMemMapPhysicalPages` mappings.
- The next blocking boundary is `ID3D12DeviceX.ext_slot[133]`, which returns
  `E_NOTIMPL` (`0x80004001`) from the current device extension stub. The guest then
  performs teardown/cleanup calls and still exits via its own guest `BREAKPOINT`
  (`0x80000003`).
- Zero host/external VEH faults and zero guest `ACCESS_VIOLATION` were observed.
- Device extension slot 133 is a separate D3D12 slice (follow-up issue) and is not
  implemented in this PR.
