# TLS Bridge 11-Word Win64 Argument Fix Plan (issue #181)

## 1. Context and verified root cause

Base: `fix/181-tls-bridge-11-args` at `61c4ac4` (`main`). This 0-CPU Planner read only
repository source, public Win64 ABI documentation, and the privacy-safe issue #181 contract
summary. No builds, tests, GPU runs, locks, commits, pushes, or writes outside this plan were
performed.

Privacy-safe observed contract: an 11-word Win64 call (`this` + 3 register arguments + 7 stack
words) needs the 7th stack word preserved across the guest-to-host TLS bridge. Observed device
discovery slot 127 (`CreateCommittedResource3`-style shape) is such a call, with the last two
stack words `riidResource` and `ppvResource`. On the TLS-swap path the bridge currently copies
only the first six stack words, omitting the 7th stack word copy
`[new_rsp+0xB0] -> [new_rsp+0x50]`. As a result the handler receives an uninitialized/zero
`ppvResource` slot, takes its null-output capability-probe path and returns `S_FALSE` instead of
creating the requested resource; the guest's back-buffer pool stays unused and its assertion
fires.

This is a reusable ABI-bridge correctness fix for all Win64 calls of up to 11 words. It makes
no slot-127 semantic changes and adds no title-specific behavior.

### 1.1 Verified current source

- `crates/nyxia-hle/src/tls_bridge.rs:11-18` (module docs): lines 15-16 say the bridge
  "copies up to 6 stack arguments (supporting up to 10-argument Win64 calls)".
- `crates/nyxia-hle/src/tls_bridge.rs:363-406` (`nyxia_guest_to_host_bridge` `global_asm!`):
  `sub rsp, 0x58` / `.seh_stackalloc 0x58` / `.seh_endprologue`, six copy pairs
  (`[rsp+0x80]..[rsp+0xA8]` -> `[rsp+0x20]..[rsp+0x48]`), clear `in_guest`, switch
  `gs:[0x58]` to host TLS, `call r10`, restore guest TLS/`in_guest`, `add rsp, 0x58; ret`;
  early-exit fast path at `2:` does `add rsp, 0x58; jmp r10`.
- `crates/nyxia-hle/src/tls_bridge.rs:718-989` (Windows x64 unit tests): existing
  `trampoline_passthrough_works_when_no_frame` and
  `trampoline_swaps_gs_58_with_active_swap_frame` exercise 6-argument host functions (first two
  stack words) on fast and TLS-swap paths; `HostTlsEntryGuard` tests cover swap-frame/TLS state.
- `crates/nyxia-hle/tests/live_boot_tests.rs:1801-1967`: synthetic PE slot-0 local-exec 6-arg
  trampoline roundtrip and ExitProcess restore/ret-sp tests; lines 1969-2139 cover SEH unwind
  through the bridge.
- `crates/nyxia-hle/tests/guest_pe_e2e.rs:1393-1411`: compares wrapped-thunk addresses only;
  no stack-argument assumption.
- `crates/nyxia-d3d12/src/xbox_device.rs:29-49` and `crates/nyxia-d3d12/src/device.rs:4385-4455`:
  slot-127 ABI is already declared and documented as 11 words (`this` + 3 registers + 7 stack
  words), so no `nyxia-d3d12` change is required.

### 1.2 Frame and offset arithmetic (verified)

At bridge entry (guest `call` to the 24-byte stub, stub `jmp`s to the bridge; stub does not alter
`rsp`):

- `old_rsp` = caller's pre-call `rsp` (`R`) minus 8; `[old_rsp]` is the guest return address;
  `old_rsp % 16 == 8`.
- Win64 argument layout relative to `old_rsp`: registers `rcx/rdx/r8/r9` = words 1-4 (no stack
  copy); guest shadow space `[old_rsp+0x08..0x28)`; stack words start at `[old_rsp+0x28]`
  (word 5) through `[old_rsp+0x58]` (word 11).
- After `sub rsp, 0x58`: `new_rsp = old_rsp - 0x58`.
  - Frame size `0x58` = `0x20` bytes callee shadow space + `7 * 8 = 0x38` bytes stack-argument
    homes. The frame already has exactly enough room for seven stack words.
  - Guest return address is at `[new_rsp+0x58]`; guest shadow space is
    `[new_rsp+0x60..0x80)`.
  - At `call r10`, the callee entry `rsp = new_rsp - 8`; callee shadow space is
    `[callee_rsp+8..+0x28)` = `[new_rsp..+0x20)`, and callee stack words 5-11 are at
    `[callee_rsp+0x28..+0x60)` = `[new_rsp+0x20..+0x58)`.

| Win64 word | Location at guest/bridge entry | Source at `new_rsp` | Destination at `new_rsp` | Callee entry location |
|---|---|---|---|---|
| 1-4 (registers) | `rcx`, `rdx`, `r8`, `r9` | unchanged | unchanged | same registers |
| 5 (stack 1) | `[old_rsp+0x28]` | `[rsp+0x80]` | `[rsp+0x20]` | `[callee_rsp+0x28]` |
| 6 (stack 2) | `[old_rsp+0x30]` | `[rsp+0x88]` | `[rsp+0x28]` | `[callee_rsp+0x30]` |
| 7 (stack 3) | `[old_rsp+0x38]` | `[rsp+0x90]` | `[rsp+0x30]` | `[callee_rsp+0x38]` |
| 8 (stack 4) | `[old_rsp+0x40]` | `[rsp+0x98]` | `[rsp+0x38]` | `[callee_rsp+0x40]` |
| 9 (stack 5) | `[old_rsp+0x48]` | `[rsp+0xA0]` | `[rsp+0x40]` | `[callee_rsp+0x48]` |
| 10 (stack 6) | `[old_rsp+0x50]` | `[rsp+0xA8]` | `[rsp+0x48]` | `[callee_rsp+0x50]` |
| 11 (stack 7, missing today) | `[old_rsp+0x58]` | `[rsp+0xB0]` | `[rsp+0x50]` | `[callee_rsp+0x58]` |

Destinations span `[new_rsp+0x20..+0x58)`; sources span `[new_rsp+0x80..+0xB8)`. They are
disjoint (gap contains the guest return address and guest shadow space), so the in-place copy is
safe in any order. The highest source read is exactly word 11 at `[new_rsp+0xB0..+0xB8)`; no
byte beyond the 7th stack word is read, and the guest return address at `[new_rsp+0x58]` is never
written.

## 2. Clean-room sources and provenance

Only public Win64 x64 ABI documentation (first four integer/pointer arguments in
`rcx`/`rdx`/`r8`/`r9`, 32-byte shadow space, remaining 8-byte stack slots at entry
`[rsp+0x28]` onward, 16-byte stack alignment before `call`; Microsoft Learn x64 calling
convention and public `D3D12` `CreateCommittedResource3` contract), this repository, and the
privacy-safe issue #181 summary are used. No external/private runtime code, structs, raw logs,
raw addresses/RVAs, module names, machine paths, session IDs, or title data are copied or
recorded. All test values are synthetic scalars.

## 3. Exact source change

### 3.1 Assembly (`crates/nyxia-hle/src/tls_bridge.rs`, inside `nyxia_guest_to_host_bridge`)

After the six existing copy pairs (currently line 390, immediately after
`"    mov qword ptr [rsp + 0x48], rax"`) and before
`"    mov qword ptr [r11 + 0x10], 0"` (line 391), add one pair:

```text
"    mov rax, qword ptr [rsp + 0xB0]",
"    mov qword ptr [rsp + 0x50], rax",
```

Keep everything else in the `global_asm!` unchanged:

- `sub rsp, 0x58`, `.seh_stackalloc 0x58`, `.seh_endprologue`, and
  `.seh_handler nyxia_bridge_seh_handler, @unwind` remain exact; the frame size does not
  change because `[new_rsp+0x50..0x58)` is already inside the `0x58` frame.
- Do not change the frame to `0x60`: entry `rsp % 16 == 8`; subtracting `0x58` (`0x58 % 16 == 8`)
  yields `new_rsp % 16 == 0` (16-byte aligned before `call r10`), and `call` pushes 8 so callee
  entry `rsp % 16 == 8` as Win64 requires. A `0x60` frame would misalign the call.
- Register clobber safety and ordering: both added `mov`s execute after the frame allocation
  and after all early branch checks, and before clearing `in_guest` (at `[r11+0x10]`), before
  reading `host_tls_ptr` into `rax`, before switching `gs:[0x58]`, and before `call r10`. The
  copy uses only volatile `rax` as scratch; `rax` is not an integer argument register
  (`rcx`/`rdx`/`r8`/`r9` are untouched), `r10` still holds the real host target, `r11` still
  holds the swap frame pointer for the subsequent TLS switch, and no XMM/vector register is
  touched. Flags are not live across the copy. The host target's return value in `rax` is not
  disturbed by the post-call restore sequence.
- Fast path `2: add rsp, 0x58; jmp r10` stays unchanged: when the TEB offset is zero, no swap
  frame is installed, or `in_guest == 0`, the bridge tail-jumps directly to the target with the
  caller's original stack untouched and all seven stack words already in their native Win64
  positions. No copy is performed on this path.
- Existing restore sequence (`NYXIA_SWAP_TEB_OFFSET` reload, frame lookup, set `in_guest = 1`,
  write guest TLS pointer, `add rsp, 0x58`, `ret`) stays unchanged. The guest return address at
  `[new_rsp+0x58]` remains intact for `ret`.

### 3.2 Module documentation (`crates/nyxia-hle/src/tls_bridge.rs:14-18`)

Update the module-level doc sentence from "copies up to 6 stack arguments (supporting up to
10-argument Win64 calls)" to "copies up to 7 stack arguments (supporting up to 11-argument
Win64 calls)" (wording kept consistent with the surrounding paragraph and `xbox_device.rs`'s
11-word description). No other doc/comment changes are needed in active source.

## 4. File-touch matrix and repository search

| File | Change |
|---|---|
| `crates/nyxia-hle/src/tls_bridge.rs` | Add the 7th stack-word copy pair `[rsp+0xB0] -> [rsp+0x50]` in `nyxia_guest_to_host_bridge`; update module docs from 6 stack/10-argument to 7 stack/11-argument wording; add focused unit test(s) in the existing `#[cfg(all(test, windows, target_arch = "x86_64"))] mod tests`. No changes to `wrap_host_thunk`, swap-frame layout, SEH handler, `GuestTlsExecScope`, `HostTlsEntryGuard`, or fast path. |
| `crates/nyxia-hle/tests/live_boot_tests.rs` | Untouched. Existing `windows_x64_slot0_local_exec_and_6arg_trampoline_roundtrip`, ExitProcess restore/ret-sp test, SEH unwind tests, and slot-0 local-exec/TLS tests remain regressions. |
| `crates/nyxia-hle/tests/guest_pe_e2e.rs` | Untouched; only checks wrapped thunk address equality for system exports, no stack-word behavior. |
| `crates/nyxia-hle/tests/win32_tail_tests.rs` | Untouched; wrapped thunk callbacks use at most 3 arguments. |
| `crates/nyxia-hle/src/{tls.rs,modules.rs,exception_dispatch.rs,lib.rs}` | Untouched; swap-frame layout, export wrapping, exception dispatch, and module exports need no change. |
| `crates/nyxia-d3d12/src/{device.rs,xbox_device.rs}` and `crates/nyxia-d3d12/tests/*` | Untouched; slot 127 already documents/declares the 11-word ABI; no slot-127 semantic or public-slot changes. |
| `Cargo.toml`, `Cargo.lock`, `THIRD_PARTY.md`, `README.md`, `AGENTS.md`, `docs/*` | Untouched; no new dependencies and no documentation references to the old bridge limit. |
| `designs/m8l-cmdlist-ext-131-132-plan.md` (historical) | Not edited. Its historical observation about "six forwarded stack homes" / a 12-word scratch probe is a design-record artifact; do not rewrite historical design docs. No production code depends on it. |
| `designs/tls-bridge-eleven-word-plan.md` | This plan; Author may append a privacy-safe implementation/gate addendum per repository convention without pinned test counts or private data. |

Repository search results for old assumptions:

- Active source matches for `6 stack` / `10-argument` are only
  `crates/nyxia-hle/src/tls_bridge.rs:15-16` (updated by this slice).
- `crates/nyxia-d3d12/src/xbox_device.rs:29-36` already states the 11-word / seven-stack-slot
  shape (`[rsp+0x28]` through `[rsp+0x58]`); `device.rs:4385-4393` already documents the exact
  11-word slot-127 layout. No update needed.
- Historical `designs/m8l-cmdlist-ext-131-132-plan.md` lines referencing six forwarded stack
  homes and a 12-word probe are historical design text (left untouched). Its note that words
  beyond the forwarded range read bridge-frame residue/return-address slots is consistent with
  the old bridge and is superseded for word 11 by this fix; handlers still ignore words beyond
  their declared contract.
- Other "six" search hits (`crates/nyxia-d3d12/tests/shader_cache_tests.rs` console
  six-argument ABI comments, `crates/nyxia-d3d12/tests/descriptor_heap_tests.rs` "six setters")
  are unrelated to the TLS bridge; leave untouched.

Linux/non-Windows cfg impact:

- `win64` module and its `global_asm!` are compiled only under
  `#[cfg(all(windows, target_arch = "x86_64"))]` (`crates/nyxia-hle/src/tls_bridge.rs:106,246`).
  The public `slot0_bridge_available` returns `false` and `wrap_host_thunk` returns `real_addr`
  unchanged off Windows x64. The new unit test stays inside the existing Windows x64 test
  module; no `cfg` changes and no non-Windows behavior change. Linux `linux-check` should
  compile the doc wording change and all unchanged code exactly as before.

## 5. Test design

### 5.1 Selected smallest deterministic test

Add to `crates/nyxia-hle/src/tls_bridge.rs`, inside the existing
`#[cfg(all(test, windows, target_arch = "x86_64"))] mod tests`, one new host target and one new
test function (synthetic scalar constants only; no GPU, title data, or new dependencies; no
helper assembly required):

- Host target `eleven_word_host_fn`:
  ```rust
  #[allow(clippy::too_many_arguments)]
  extern "win64" fn eleven_word_host_fn(
      a1: u64, a2: u64, a3: u64, a4: u64,
      a5: u64, a6: u64, a7: u64, a8: u64,
      a9: u64, a10: u64, a11: u64,
  ) -> u64
  ```
  - Compares all 11 received words against a module-level synthetic constant array
    `ELEVEN_SENTINELS: [u64; 11]` (for example distinct non-pointer patterns `0x1111_1111_1111_1111`
    through `0xBBBB_BBBB_BBBB_BBBB`; never dereferenced). Sets bit `i` (0-based) in the returned
    `u64` mask when argument `a{i+1}` differs from its sentinel.
  - Also verifies host TLS is active inside the target by comparing
    `crate::tls::read_gs_tls_pointer()` with a `static EXPECTED_HOST_TLS: AtomicUsize` set by the
    test before invoking; set bit 63 on mismatch. (This runs under the active TLS-swap path and
    proves `gs:[0x58] == host_tls_ptr` at the target; no guest memory is accessed.)
  - Returns `0` only when all 11 words and host TLS match; otherwise returns the mismatch mask.
- Test `trampoline_preserves_eleven_win64_words_on_tls_swap_path`:
  1. `assert!(slot0_bridge_available());`
  2. Read current host `gs:[0x58]` pointer (same inline-asm read used by
     `trampoline_swaps_gs_58_with_active_swap_frame`), store it in `EXPECTED_HOST_TLS`.
     Create `guest_slot0` and a one-entry `guest_table`, build
     `Box<ThreadTlsSwapFrame::new(host_ptr, guest_table.as_mut_ptr())>`.
  3. `let stub = wrap_host_thunk(eleven_word_host_fn as *const () as usize);` assert `stub != 0`
     and `stub != real_addr`; transmute to
     `extern "win64" fn(u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64) -> u64`.
  4. Fast-path check (regression): before installing the swap frame (or with `in_guest == 0`),
     call the wrapped thunk with the 11 sentinels and assert result `0`, proving the unchanged
     `jmp r10` fast path preserves all 11 words.
  5. TLS-swap path check: `win64::set_thread_swap_frame(&mut *frame)`; enter
     `let exec = GuestTlsExecScope::enter();` assert `read_gs_tls_pointer() == guest_table.as_mut_ptr()`
     and `frame.in_guest == 1`. Call the wrapped thunk with the same 11 sentinels and assert
     result `0` (failure diagnostics can print the mismatch mask). Assert inside the scope that
     `gs:[0x58]` is still `guest_table` and `frame.in_guest == 1`, drop `exec`, assert gs is
     restored to `host_ptr` and `frame.in_guest == 0`, then clear the swap frame with
     `set_thread_swap_frame(std::ptr::null_mut())`.

Why this exercises the real bug and how it behaves before/after the fix:

- The call through the wrapped stub takes the TLS-swap path (`in_guest == 1`), where the bridge
  allocates `0x58`, copies stack words, switches to host TLS, calls the host target, and
  restores guest TLS. The target's parameter 11 is compiled per Win64 at callee
  `[rsp+0x58]` = bridge `[new_rsp+0x50]`.
- Before the fix, the new copy pair is absent, so `[new_rsp+0x50]` remains uninitialized bridge
  frame residue rather than the supplied 11th sentinel; `eleven_word_host_fn` sets bit 10 and
  returns nonzero, and the swap-path `assert_eq!(result, 0)` fails deterministically on the
  word-11 mismatch (the fast-path check and words 1-10 still match, isolating the missing 7th
  stack copy). The residue value is never dereferenced.
- After the fix, the seventh pair copies `[new_rsp+0xB0]` (word 11 sentinel) into
  `[new_rsp+0x50]`; all 11 words and host TLS check out, result is `0`, and guest TLS/`in_guest`
  restore checks pass.
- The test covers register words 1-4 and all stack words 5-11; words 5-10 are the existing
  six-word copy range (regression) and word 11 is the new 7th stack word. It uses no helper
  assembly because Rust's `extern "win64"` call with 11 parameters emits the standard
  4-register + 7-stack-word layout.

### 5.2 Existing regressions to keep green (no edits)

- `tls_bridge.rs` unit tests: `trampoline_passthrough_works_when_no_frame` (fast path,
  6-arg/first two stack words), `trampoline_swaps_gs_58_with_active_swap_frame` (TLS-swap path,
  6-arg/first two stack words, gs restore), and all `host_tls_entry_guard_*` tests (swap-frame,
  `in_guest`, refreshed-table, and fail-closed behavior).
- `live_boot_tests.rs` Windows x64 tests: `windows_x64_slot0_local_exec_and_6arg_trampoline_roundtrip`
  (synthetic PE slot-0 local-exec + 6-arg imported host thunk + host TLS preservation),
  `windows_x64_slot0_exit_process_restores_host_tls_and_ret_sp`, and
  `windows_x64_slot0_seh_unwinds_through_bridge_to_guest_handler` (`.seh_stackalloc 0x58` /
  unwind handler path unchanged).
- `guest_pe_e2e.rs` wrapped-thunk address identity checks and `win32_tail_tests.rs` wrapped
  callback tests; all `nyxia-d3d12` slot-127 and public-slot test suites remain unchanged and
  green.

## 6. Invariants and failure modes

| ID | Invariant / failure mode |
|---|---|
| I1 | **Stack offset arithmetic:** stack word `k` (word number 5..=11) maps source `[new_rsp + 0x80 + (k-5)*8]` to destination `[new_rsp + 0x20 + (k-5)*8]`; word 11 maps `[new_rsp+0xB0] -> [new_rsp+0x50]` and reaches callee `[callee_rsp+0x58]`. An off-by-8 source or destination error shifts every later word or clobbers the wrong slot and is caught by the exact 11-word test; the added pair must be adjacent to and after the existing six pairs, not a replacement. |
| I2 | **Shadow-space semantics:** the 32-byte callee shadow space is `[new_rsp..+0x20)` (callee entry `[rsp+8..+0x28)`); it is scratch owned by the callee and is not copied from the guest. Stack argument homes begin at `[new_rsp+0x20]`; the guest shadow space `[new_rsp+0x60..0x80)` and guest return address `[new_rsp+0x58]` are not arguments and must not be copied or altered. |
| I3 | **0x58 frame bounds:** destination `[new_rsp+0x50..+0x58)` is the final qword of the `sub rsp, 0x58` frame; no write occurs at or above `new_rsp+0x58`. `.seh_stackalloc 0x58`, `.seh_endprologue`, and the SEH handler remain exactly correct; do not enlarge to `0x60` (would break call alignment and is unnecessary since `0x58 == 0x20 + 7*8`). Guest return address survives for `add rsp, 0x58; ret`. |
| I4 | **Source/destination overlap:** destination `[new_rsp+0x20..0x58)` and source `[new_rsp+0x80..0xB8)` are disjoint, separated by the intact guest return address and shadow space; in-place copying is safe and copy order is irrelevant (adding the 7th pair last matches the ascending table). Source stack remains unchanged for guest caller cleanup. |
| I5 | **16-byte alignment before call:** bridge entry `rsp % 16 == 8`; `sub rsp, 0x58` (`0x58 % 16 == 8`) yields `new_rsp % 16 == 0` before `call r10`; callee entry `rsp % 16 == 8` (`[callee_rsp+8]` 16-byte aligned). No frame size or call-site alignment change. |
| I6 | **Callee entry stack layout:** after `call r10`, callee shadow space `[callee_rsp+8..+0x28)` = `[new_rsp..+0x20)` and callee stack words 5..11 at `[callee_rsp+0x28..+0x60)` = `[new_rsp+0x20..+0x58)`. The new pair fills the last stack word (`ppvResource` in observed slot-127 calls) without shifting any earlier word. |
| I7 | **Fast path preserved:** when TEB offset is zero, swap frame is null, or `in_guest == 0`, `2: add rsp, 0x58; jmp r10` tail-jumps to the target with the caller's original stack and all seven stack words already in native positions; no copy, no shadow-space writes, and `r10` (target) is untouched on all branch paths. |
| I8 | **No over-read beyond 7 stack words / no guest dereference:** highest source access is the 8-byte qword at `[new_rsp+0xB0]` (word 11, caller stack `[old_rsp+0x58]`); the bridge never reads `[new_rsp+0xB8]` or any caller stack beyond the 11th word, never dereferences any guest pointer/argument (`riidResource`, `ppvResource`, descriptors, etc.), and only copies raw scalar qwords from its own frame and the caller's declared stack-argument range. |
| I9 | **Register, TLS, and unwind integrity:** only volatile `rax` is used as scratch; `rcx/rdx/r8/r9` argument registers, all XMM registers, `r10` target, and `r11` swap-frame pointer before call are preserved as required. `in_guest` clearing, `gs:[0x58]` host-TLS switch, post-call guest-TLS/`in_guest == 1` restore, and `rax` return value are unchanged. SEH unwind metadata and handler are unchanged; existing ExitProcess/SEH/HostTlsEntryGuard tests cover them. |
| I10 | **Scope/public behavior:** no changes to `crates/nyxia-d3d12`, slot-127 validation/probe/QI/host behavior, public slots, feature reporting, or Windows-origin vtables. The fix is a generic bridge ABI preservation change, not a title-specific workaround. |
| I11 | **Privacy and test naming:** synthetic scalar sentinels only; generic test/helper names (`eleven_word_host_fn`, `trampoline_preserves_eleven_win64_words_on_tls_swap_path`); no title names, module names, raw logs, raw addresses/RVAs, machine paths, session IDs, or guest memory dumps in tracked files/plan/PR text; no pinned test counts. |

Failure-mode summary:

| Failure mode | Effect / prevention |
|---|---|
| 7th stack word omitted on TLS-swap path (current bug) | Callee reads stale/zero slot; observed slot 127 behaves as null-output probe (`S_FALSE`) and guest back-buffer pool assertion fires. Fixed by the `[new_rsp+0xB0] -> [new_rsp+0x50]` copy; caught pre-fix by new bit-10 mismatch test. |
| Wrong source offset (e.g. `[rsp+0xA8]` duplicated or `[rsp+0xB8]`) | Word 11 stale or over-read/return-address leak; exact 11-word sentinel test fails; keep source `+0xB0`. |
| Wrong destination offset (e.g. `[rsp+0x58]` or `[rsp+0x48]`) | Would overwrite guest return address or duplicate word 10 while leaving word 11 stale; frame/return would fail; keep destination `+0x50`. |
| Frame enlarged to `0x60` | Misaligns `call r10` (callee entry `rsp % 16 == 0` instead of 8) and mismatches SEH; keep `0x58`. |
| Copy placed after TLS/in_guest mutation or after `call` | Mutates guest/host state before stack forwarding completes or callee reads wrong slot; keep copy before `in_guest` clear/`gs` switch/`call r10`. |
| Fast path changed to allocate/copy | Breaks direct tail-jump stack layout; keep `2:` unchanged and verify 11-word fast-path call in test. |

## 7. Formal-soundness checklist (Author verifies after implementation)

- [x] Offset proof: table mapping for words 5..11 verified against asm; new pair is
  `mov rax, qword ptr [rsp + 0xB0]` / `mov qword ptr [rsp + 0x50], rax`, placed after the six
  existing pairs and before `mov qword ptr [r11 + 0x10], 0`; all earlier pairs unchanged.
- [x] Frame/bounds proof: `sub rsp, 0x58`, `.seh_stackalloc 0x58`, `.seh_endprologue`,
  `.seh_handler nyxia_bridge_seh_handler, @unwind` unchanged; destination range
  `[new_rsp+0x20..0x58)` stays inside frame; source range `[new_rsp+0x80..0xB8)` disjoint;
  return address at `[new_rsp+0x58]` untouched; no read past `[new_rsp+0xB0..0xB8)`.
- [x] Alignment proof: `0x58` frame keeps `new_rsp % 16 == 0` before `call r10` and callee entry
  `rsp % 16 == 8`; no frame-size change.
- [x] Register/TLS/SEH proof: only volatile `rax` scratch; `rcx/rdx/r8/r9`/XMM/`r10`/`r11`
  semantics preserved; TLS/in_guest switch/restore and fast path `2:` unchanged; existing
  gs-restore, SEH unwind, ExitProcess, and HostTlsEntryGuard tests pass.
- [x] Test proof: new `trampoline_preserves_eleven_win64_words_on_tls_swap_path` exercises
  fast path and TLS-swap path with 11 words; before the fix the swap-path assertion fails on
  word-11 mismatch (bit 10); after the fix returns `0`; host TLS observed active and guest TLS
  restored; existing 6-arg swap/passthrough and live-boot slot-0 regressions pass.
- [x] Scope proof: only `crates/nyxia-hle/src/tls_bridge.rs` (asm, module docs, tests) changes;
  no `nyxia-d3d12` or public/slot-127 behavior changes; no new dependencies/Cargo changes; no
  historical design docs edited; active-source search confirms no remaining "6 stack" /
  "10-argument" bridge docs.
- [x] Privacy proof: plan/test/code use generic names and synthetic scalar constants only; no
  title names, module names, raw logs/addresses/RVAs/machine paths/session IDs; no pinned test
  counts; privacy scan self-test and repository scan clean.
- [x] Gate proof: all commands below exit 0 under the lock protocol; release smoke reports
  `validation_errors=0`; results recorded privacy-safely (counts only in PR body, never in
  tracked docs/plan).

## 8. Local verification expectations (Author)

Run on the final implementation head under the repository's atomic lock protocol: acquire
`cpu-heavy.lock` before any local `cargo fmt --all -- --check`, `cargo doc`, `cargo check`,
`cargo test`, or `cargo build`, releasing in `finally`; acquire `heavy.lock` before the GPU
release smoke run (one GPU process at a time), releasing in `finally`. Use the MSVC toolchain
and shared `CARGO_TARGET_DIR` cache; do not run `cargo fmt --all` to rewrite untouched files
(only format changed files if needed); on PowerShell 5.1 use one command per line and check
exit codes; set `VK_LOADER_LAYERS_DISABLE=~implicit~` if implicit Vulkan layers interfere with
validation.

```powershell
cargo fmt --all -- --check
$env:RUSTDOCFLAGS = '-D warnings'
cargo doc --workspace --no-deps --locked
cargo check --workspace --all-targets --locked
cargo test --workspace --locked
cargo build --release -p nyxia-app --locked
# Under heavy.lock (and cpu-heavy.lock if invoking cargo), with
# VK_LOADER_LAYERS_DISABLE=~implicit~ as needed:
cargo run --release -p nyxia-app --locked -- --smoke --device 0 --validation
python -I tools/privacy_scan.py --self-test
python -I tools/privacy_scan.py .
```

Expected: all commands exit 0; fmt/doc/check/workspace tests green; release build succeeds;
smoke with `--device 0 --validation` reports `validation_errors=0`; privacy self-test passes
and repository scan reports `RESULT PASS` / `0 hit(s)`. Known unrelated parallel-test flakes
may appear in the workspace test run; use the documented serial/smaller-thread-count run mode
under the lock without modifying tests or code to mask them, and record live test counts only
in the PR description or release notes (never in the plan, `AGENTS.md`, `README.md`, or code
comments). Ensure this plan and all changed files are present for the scan while leaving no
scratch files, logs, or temporary artifacts in the repository.

Privacy-safe PR evidence lines (filled live by the Author): `Closes #181`, `Demo:` synthetic
11-word TLS-swap/fast-path bridge test plus release smoke `validation_errors=0`, `Visual: N/A
(no rendering/GUI changes; smoke validation_errors=0)`, `Reuses:` existing TLS swap frame,
wrapped-thunk trampoline pool, and slot-127 handler unchanged, `Removes:` no requirements. No
title names/identifiers, archive names, raw logs, pointers/addresses/RVAs, module names,
machine paths, or session IDs in PR/plan/tracked files.

## 9. Implementation addendum (Author, privacy-safe)

- [x] Implemented the seventh stack-word copy pair (`[new_rsp+0xB0] -> [new_rsp+0x50]`) after
  the six existing pairs and before clearing `in_guest`, switching TLS, and calling `r10`;
  frame size `0x58`, SEH metadata, restore sequence, alignment, and fast path `2:` remain
  unchanged.
- [x] Updated module documentation to 7 stack arguments / 11-argument Win64 calls; added the
  synthetic scalar 11-word unit test and host target in the existing Windows x64 test module.
  The regression test was observed failing on the word-11 mismatch before the copy pair was
  added and passing after it, covering fast path, TLS-swap path, host-TLS observation, and
  guest-TLS/`in_guest` restore.
- [x] File scope: only `crates/nyxia-hle/src/tls_bridge.rs` (assembly, module docs, unit test)
  and this plan changed; no `nyxia-d3d12`, public-slot/slot-127 semantics, Cargo/manifest, or
  historical design-doc changes and no new dependencies.
- [x] Verification: local fmt/doc/check/workspace tests/release build/release smoke
  (`validation_errors=0`) and privacy self-test plus repository scan passed under the lock
  protocol; live gate results and counts are recorded only in the PR description, not in this
  plan or tracked files.
- [x] Evidence lines in the PR use `Demo:` synthetic 11-word TLS-swap/fast-path unit test plus
  release smoke `validation_errors=0`, `Visual: N/A`, `Reuses:` existing TLS bridge
  frame/SEH/swap-frame/tests and the existing 11-word slot-127 contract, and `Removes:` the
  6-stack-word / 10-argument bridge limitation.
- Deferred: the live title probe is deferred to the Coordinator/orchestrator post-merge. This
  change claims no title-specific behavior and no boundary advancement; slot-127 behavior is
  unchanged.
