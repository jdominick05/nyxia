# Plan — Issue #145: Mach-O x86_64 setjmp/longjmp symbols and Rosetta x86_64 `nyxia-app` bring-up

- Issue: #145 — `fix(hle): Mach-O x86_64 setjmp/longjmp symbols and Rosetta x86_64 nyxia-app bring-up`
- Role: 0-CPU, read-only Planner. This file is the Planner's only artifact; no build, test, GPU run, or commit was performed.
- Branch/state: `feat/macos-rosetta-x86` is currently based on `dc6e30e`. Coordinator reports `main` advanced to `cf648a4` (#144 merged). The author will sync the branch with updated `main` before implementation/guest verification; this plan does not require rebasing the planner branch. `main` at `cf648a4` supplies the #143 Darwin `nyxia-os` layer (`default_memory`/`default_clock`/`default_page_watch`) needed by the macOS guest run.
- Scope: fix the two Mach-O assembly symbol names in `crates/nyxia-hle/src/kernel.rs`; bump the three workspace Gantry git dependencies to Gantry's merged macOS-bootstrap commit; update provenance; run the verification matrix below. No Windows/Linux behavior change, no `GuestJumpBuf` layout or control-flow change, no Gantry source edit, no nyxia-app/os/d3d12 source edit, no new dependency, no CI job, no validation-layer workaround.

## 1. Goal and verified base facts

Make the x86_64 macOS (Rosetta 2) build link and run the headless Vulkan smoke through Gantry's macOS bootstrap, while preserving existing Windows/Linux behavior.

- `crates/nyxia-hle/src/kernel.rs` defines `GuestJumpBuf` (`#[repr(C)]`, `Default`) and, under `#[cfg(target_arch = "x86_64")]`, a `global_asm!` block exporting `nyxia_hle_setjmp` and `nyxia_hle_longjmp` without leading underscores. The `unsafe extern "win64"` block declares `nyxia_hle_setjmp(buf: *mut GuestJumpBuf) -> u32` and `nyxia_hle_longjmp(buf: *const GuestJumpBuf) -> !`.
- `run_guest_entry` stack-pins `GuestJumpBuf`, saves `GUEST_EXIT_ENV` with a drop guard, calls `nyxia_hle_setjmp`, and runs the closure only on return `0`; return `1` yields `None` and the stored `GUEST_EXIT_CODE`. `exit_process_impl` records the exit code and calls `nyxia_hle_longjmp` when the TLS env is non-null. `ExitProcess`/`TerminateProcess` thunks route to this path.
- On x86_64 Mach-O, Rust/LLVM emits a leading underscore for C-like external symbols, so the compiler references `_nyxia_hle_setjmp` and `_nyxia_hle_longjmp`. The assembler emits the literal labels written in `global_asm!`; the current labels have no underscore, producing the observed undefined-symbol final-link failure. On ELF (`nyxia_hle_*`) and COFF (`nyxia_hle_*`) the existing labels are correct.
- The other `global_asm!` in the workspace (`crates/nyxia-hle/src/tls_bridge.rs`) is inside `#[cfg(all(windows, target_arch = "x86_64"))]` and uses Windows SEH, so it is not part of this macOS fix.
- Workspace Gantry dependencies in root `Cargo.toml` (`gfx10-spv`, `gantry-host-api`, `gantry-host`) are all pinned to `067f3d94359f8482e7e55eda6fba28022728f99d`; `Cargo.lock` carries the same rev for those three packages and `THIRD_PARTY.md` lists `067f3d9`. Gantry PR #17 (`Closes #12`, macOS loader discovery, `VK_KHR_portability_enumeration`, `VK_KHR_portability_subset` negotiation) was still open at plan time; the coordinator supplies the exact merged Gantry `main` commit SHA. Do not pin the unmerged PR head.

## 2. Exact Mach-O symbol naming fix

In `crates/nyxia-hle/src/kernel.rs`, keep one assembly instruction body and parameterize only the two exported label strings (e.g. a small private `macro_rules!` invoking `global_asm!` with `concat!(".global ", $label)` and `concat!($label, ":")`, or equivalent cfg-selected expansion):

| Active target cfg | `setjmp` label | `longjmp` label |
|---|---|---|
| `all(target_arch = "x86_64", target_os = "macos")` | `_nyxia_hle_setjmp` | `_nyxia_hle_longjmp` |
| `all(target_arch = "x86_64", not(target_os = "macos"))` | `nyxia_hle_setjmp` | `nyxia_hle_longjmp` |
| `not(target_arch = "x86_64")` | no asm emitted | no asm emitted |

Rules:

- Exactly one cfg arm expands on x86_64; both `.global` directives and the corresponding labels in that arm get the same name. Do not emit both variants.
- Mach-O labels are written with **one** leading underscore because the assembler uses the text literally; the Rust `extern` block identifiers remain `nyxia_hle_setjmp` / `nyxia_hle_longjmp` unchanged, so the compiler adds the Mach-O prefix to its references. Do not rename the Rust items or add `#[link_name]`/manual aliases (renaming would make rustc reference `__nyxia_*`).
- Linux ELF and Windows COFF labels stay byte-for-byte `nyxia_hle_setjmp` / `nyxia_hle_longjmp`. Keep the existing `#[cfg(target_arch = "x86_64")]` on the `unsafe extern "win64"` declaration and on `run_guest_entry`/`exit_process_impl` paths.
- Add a brief code comment stating the Mach-O leading-underscore convention and that ELF/COFF names are unchanged.
- No change to instructions, operand order, `GuestJumpBuf` fields/offsets, `run_guest_entry`, `GUEST_EXIT_ENV`, or `exit_process_impl`.

## 3. Why `extern "win64"` is valid on x86_64 macOS and matches the assembly

`extern "win64"` is a Rust calling-convention ABI on x86_64, independent of target OS or object format. On macOS it tells rustc to compile the declaration/call boundary with Microsoft x64 rules rather than the host's default SysV rules, while normal Mach-O symbol mangling still prefixes the external name with `_`. Object format, symbol mangling, and calling convention are separate concerns.

- At a Win64 call boundary, the first integer argument (`buf`) is in `RCX`; return is in `EAX`; nonvolatile registers are `RBX`, `RBP`, `RDI`, `RSI`, `RSP`, `R12`–`R15`, `XMM6`–`XMM15`, and MXCSR control bits. The caller provides 32-byte shadow space and 16-byte stack alignment before `call`.
- `nyxia_hle_setjmp` reads `RCX` and stores: `rbx` 0, `rbp` 8, `rdi` 16, `rsi` 24, `r12` 32, `r13` 40, `r14` 48, `r15` 56, caller post-return `rsp = [rsp+8]` at 64, return `rip = [rsp]` at 72, `xmm6`–`xmm15` at 80..224, `mxcsr` at 240; returns `eax = 0` via `ret`.
- `nyxia_hle_longjmp` reads `RCX`, restores those GPRs/XMMs/MXCSR, loads saved `rsp` and jumps to saved `rip`, with `eax = 1`. That reproduces the state immediately after the original `setjmp` call returns a second time. `GuestJumpBuf` remains 248 bytes (alignment 8); no offset or field changes.
- This is Win64, not SysV: under SysV the first argument would be in `RDI`, `RDI`/`RSI` are volatile, XMM registers are volatile, and a red zone exists. Changing to `"C"`/SysV on macOS would break the register contract. Explicit `extern "win64"` on these items (and the HLE thunks already using it) keeps host-to-host calls and guest Win64 code on one convention under Rosetta; Rosetta translates x86_64 instructions, not OS-specific calling conventions.

### Stack alignment, red zone, and unwind

- **Alignment:** the asm routines push nothing, allocate no frame, call nothing, and do not touch shadow space. Saved `rsp+8` is the caller's pre-call RSP (16-byte aligned under Win64); `longjmp` restores it and jumps to the saved return RIP, matching a normal `ret` state. The caller cleans stack arguments as for any Win64 return. No alignment assumption beyond the compiler-emitted Win64 call sequence is introduced.
- **Red zone:** Win64 has no red zone; the asm never writes below `RSP`. The macOS host code around the call is compiled by rustc with the explicit Win64 call contract, so the host's normal SysV red-zone use is not violated across this boundary. No new stack memory is referenced except the caller-provided `GuestJumpBuf` via `RCX`.
- **Unwind:** the assembly has no CFI/unwind metadata and must not be unwound through. `setjmp` returns normally; `longjmp` deliberately performs a non-unwinding transfer out of guest/HLE frames back to the live, stack-pinned `GuestJumpBuf` in `run_guest_entry`, skipping intermediate frames by design. Because the jump lands at the `setjmp` call site with the same frame, `run_guest_entry`'s scopes and drop guard clean up normally on the return-1 path. No Rust panic may cross the asm boundary, and no unwind through `longjmp` is attempted. This is unchanged from Windows/Linux.

## 4. Gantry dependency bump

- After Gantry PR #17 lands, use the coordinator-provided exact merged `main` commit SHA `NEW_SHA` (not PR head `d4a053b` or another pre-merge commit).
- Edit root `Cargo.toml` `[workspace.dependencies]` so all three entries (`gfx10-spv`, `gantry-host-api`, `gantry-host`) have `rev = "NEW_SHA"`. Crate manifests already use `.workspace = true`; do not edit them.
- Refresh `Cargo.lock` so the `source` lines for exactly those three packages become `git+https://github.com/jdominick05/gantry?rev=NEW_SHA#NEW_SHA`; inspect the lock diff for no unrelated package/version churn. Gantry's bootstrap adds no dependency or `gfx10-spv` changes (confirmed between `067f3d9` and the PR branch), so no new crates are expected.
- Update the `Revision` column for the three Gantry rows in `THIRD_PARTY.md` to the new short SHA (`NEW_SHA` first 7 chars), matching existing provenance practice.
- No Nyxia call-site changes are planned: existing public Gantry APIs (`Context::new(validation, device, None)`, `VkHost::new`, `validation_errors`) are preserved. On macOS the bumped Gantry tries standard loader loading then `$VULKAN_SDK/lib/libvulkan.dylib`, Homebrew prefixes, and versioned Cellar kegs; `Context::new` enables `VK_KHR_portability_enumeration` plus the enumerate-portability flag and negotiates/enables `VK_KHR_portability_subset` features when offered. Windows/Linux loader and instance creation remain on their previous behavior (portability paths only activate when the loader/device offers them).

## 5. File-touch matrix

| Path | Change | Must not change |
|---|---|---|
| `crates/nyxia-hle/src/kernel.rs` | cfg-selected Mach-O/ELF-COFF asm labels via shared body; brief Mach-O naming comment | `GuestJumpBuf` layout, asm instructions, `extern "win64"` identifiers, `run_guest_entry`, `exit_process_impl` |
| `Cargo.toml` | New pinned `rev` for all three Gantry workspace dependencies | Any other dependency/workspace setting |
| `Cargo.lock` | Source rev for the three Gantry packages only | Any unrelated package resolution/version |
| `THIRD_PARTY.md` | Gantry `Revision` entries to new short SHA | Other provenance/dependency rows |
| `designs/macos-rosetta-x86-plan.md` | This plan (already authored) | — |

Do not modify `nyxia-os`, `nyxia-app`, `nyxia-d3d12`, Gantry sources, CI workflows, or Gantry PR branch commits.

## 6. Test and verification matrix

Author runs local gates under the repository's atomic lock protocol (`cpu-heavy.lock` for builds/tests/docs, released in `finally`; GPU runs additionally under `heavy.lock`). No machine paths/raw logs enter the repository or PR; raw guest output stays in scratch outside the repo and is summarized sanitized.

| Area | Command / condition | Expected evidence |
|---|---|---|
| Local Windows gates | `cargo fmt --all -- --check`; `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps`; `cargo check --workspace --all-targets --locked`; `cargo test --workspace --locked`; `cargo build -p nyxia-app --locked`; `python -I tools/privacy_scan.py --self-test`; `python -I tools/privacy_scan.py .` | All pass; privacy self-test 23/23 and scan `0 hit(s)`. Workspace tests include `crates/nyxia-hle/tests/pe_and_kernel_tests.rs::crt_kernel32_and_virtual_user32_hle_work_end_to_end`, whose mapped-guest `ExitProcess` path exercises `setjmp`/`longjmp` and guards COFF label behavior. |
| Windows/Linux non-regression | CI `linux-check`, `windows-check`, `linux-lavapipe`, `privacy` on PR head | ELF/COFF labels remain unprefixed; workspace tests and lavapipe smoke/visual gates pass unchanged. If a local Windows Vulkan host is available, standard `cargo run --release -p nyxia-app -- --smoke --device 0 --validation` still passes. |
| Guest target preparation | Author syncs branch with updated `main` (includes #144); installs/selects x86_64 Darwin target and universal LunarG SDK 1.4.370 in shell environment outside repo | #143 Darwin `nyxia-os` implementation is in the tree; SDK provides universal `libvulkan.dylib`, `libMoltenVK.dylib`, `MoltenVK_icd.json`, and validation layer. Set `VULKAN_SDK` (Gantry's first SDK candidate is `$VULKAN_SDK/lib/libvulkan.dylib`) plus any documented loader/ICD/layer env vars needed for the SDK's x86_64 layout. |
| Guest x86_64 link | `cargo build -p nyxia-app --target x86_64-apple-darwin --release --locked` | Builds and links on the Apple Silicon guest; no undefined `_nyxia_hle_setjmp`/`_nyxia_hle_longjmp`. This is the direct Mach-O symbol-resolution proof. |
| Guest runtime control transfer (recommended) | `cargo test -p nyxia-hle --target x86_64-apple-darwin --test pe_and_kernel_tests crt_kernel32_and_virtual_user32_hle_work_end_to_end -- --nocapture` (with target x86_64/Rosetta) | Passes under Rosetta, proving the asm bodies are reachable and restore/resume correctly on macOS, not merely link. Existing observation is that Rosetta supports the test's `protect(ExecuteRead)` anonymous-page path. |
| Rosetta functional smoke | `arch -x86_64 target/x86_64-apple-darwin/release/nyxia-app --smoke --device 0` (or invoking the x86_64 binary from an x86_64 shell) | Exit 0; output reports `nyxia smoke PASS` with Apple M3 Ultra adapter, `lanes=64`, and `validation_errors=0`. Confirms Gantry macOS loader discovery, MoltenVK enumeration via portability instance, pipeline execution, and exact readback. |
| Rosetta validation smoke + caveat | `arch -x86_64 target/x86_64-apple-darwin/release/nyxia-app --smoke --device 0 --validation` | Must run with `VK_LAYER_KHRONOS_validation` active and record exit code, summary line, error count, and exact layer messages in scratch. If LunarG 1.4.370 reports unknown struct types for portability-subset feature/properties (`1000163000`/`1000163001`) while MoltenVK completes functionally, record this as a validation-layer version caveat, not a Nyxia bug. Do not suppress or filter validation errors in code. If the layer makes the run fail solely on that caveat, report the non-validation PASS and exact sanitized layer evidence honestly; optionally note retest with an updated layer if available. |
| Evidence / PR hygiene | Capture guest and local outputs in scratch; sanitize before PR body/plan notes | Include live commit SHA, commands, pass/fail counts, adapter/lanes evidence, and layer caveat only. No machine paths, session IDs, title names, raw addresses, or raw logs committed. Visual rendering is unchanged; visual golden gates remain unaffected. |

## 7. Invariants, failure modes, and formal-soundness checklist

### Invariants

- **I1 Symbol contract:** on x86_64 macOS, emitted definitions are exactly `_nyxia_hle_setjmp` and `_nyxia_hle_longjmp`, matching rustc's Mach-O references; on x86_64 Linux/Windows they are exactly `nyxia_hle_setjmp`/`nyxia_hle_longjmp`. One cfg arm emits; non-x86_64 emits no routines and retains direct `f()` fallback.
- **I2 ABI/layout:** `extern "win64"` remains the declaration ABI on all x86_64 targets; `buf` arrives in `RCX`, return in `EAX`; assembly offsets match the unchanged `#[repr(C)]` `GuestJumpBuf` (248 bytes, alignment 8); nonvolatile Win64 state is saved/restored; `rsp`/`rip` restoration reproduces post-`ret` state and alignment.
- **I3 Control flow:** `run_guest_entry` returns closure result on normal completion, stored exit code on `longjmp` (return 1), and still restores the previous TLS env via drop guard. `exit_process_impl` still records exit code and jumps only when `GUEST_EXIT_ENV` is non-null; no panic crosses asm and no unwind is attempted through `longjmp`.
- **I4 Dependency consistency:** all three Gantry crates pin the same merged bootstrap commit SHA in `Cargo.toml`, `Cargo.lock`, and `THIRD_PARTY.md`; lock diff is scoped; `--locked` gates pass; no new dependency or API change.
- **I5 Scope/privacy:** only section 5 files change; no code copied from external emulators/private runtimes; no game data, machine-specific paths, raw logs, or session IDs in repo/PR.

### Failure modes to guard against

| Condition | Failure / prevention |
|---|---|
| macOS labels left unprefixed | Original undefined `_nyxia_hle_setjmp` / `_nyxia_hle_longjmp` at final link; fixed by macOS arm. |
| Rust extern item renamed or extra alias added | Compiler looks for double-underscore `__nyxia_*`; keep extern identifiers unprefixed. |
| Underscore applied on Linux/Windows or both cfg arms emitted | COFF/ELF link failure or duplicate/undefined symbols; cfg table and single-arm expansion prevent it. |
| ABI changed from `"win64"` to SysV/C | Wrong argument register/volatile state on macOS; keep explicit `extern "win64"`. |
| Layout/alignment drift or stack writes | Corrupt restored registers or stack on return-1; layout unchanged, asm touches no stack locals and relies on compiler Win64 alignment/shadow space. |
| Attempt to unwind through asm | No CFI and no unwinder support; preserve non-unwinding `longjmp` design. |
| Unmerged/pre-merge Gantry SHA or partial three-crate bump | Missing macOS loader/portability bootstrap or mixed Gantry revisions; wait for coordinator merged SHA and update all three + lock. |
| Missing #144 on guest branch | `nyxia-os` lacks macOS default backends; sync branch with updated `main` before guest build. |
| Wrong SDK env or validation-layer caveat misreported | Loader fallback error lists tried candidate paths; fix shell env, not repo. Report 1.4.370 portability-struct messages as layer caveat with exact evidence; never hide errors. |
| Raw guest log/machine path copied into repo/PR | Privacy scan/CI violation; use sanitized scratch summaries only. |

### Formal-soundness checklist

- [ ] Single shared asm body emits exactly one symbol pair per active cfg: `_*` on x86_64 macOS, unprefixed on other x86_64; `extern "win64"` identifiers unchanged.
- [ ] `GuestJumpBuf` layout/offsets and all asm instructions remain unchanged; `run_guest_entry` and `exit_process_impl` semantics remain unchanged.
- [ ] ABI reasoning holds: Win64 register/stack contract on x86_64 macOS, no red-zone dependency, correct post-return stack alignment, no unwind through asm.
- [ ] Gantry rev is the coordinator's merged bootstrap SHA across all three workspace entries, `Cargo.lock` three sources, and `THIRD_PARTY.md`; lock diff has no unrelated churn.
- [ ] Local Windows gates pass under locks, including the mapped-guest ExitProcess test; privacy self-test 23/23 and scan 0 hits; Linux/Windows CI unchanged.
- [ ] Guest x86_64 release build links without undefined `_nyxia_hle_*`; recommended runtime test passes under Rosetta; non-validation `--smoke --device 0` reports Apple M3 Ultra + 64 lanes + zero validation errors.
- [ ] Validation smoke runs with the layer, and any 1.4.370 portability-subset struct-type messages (1000163000/1000163001) are recorded as a layer version caveat with exact sanitized evidence and no code suppression.
- [ ] Only allowed files changed; PR evidence is privacy-safe and includes live commands/results.

## 8. Clean-room provenance

Only public specifications and public repositories are used: Apple Mach-O ABI / x86_64 macOS ABI documentation for literal leading-underscore C symbol naming; Rust language/compiler documentation for `global_asm!`, target symbol mangling, and explicit `"win64"` ABI support on x86_64; Microsoft x64 calling-convention documentation (argument/return registers, shadow space, 16-byte alignment, nonvolatile GPR/XMM/MXCSR state, no red zone); System V AMD64 ABI documentation only for the red-zone/host-call contrast; Khronos Vulkan specification and public extension documentation for `VK_KHR_portability_enumeration`, `VK_KHR_portability_subset`, and structure types 1000163000/1000163001; public LunarG/MoltenVK SDK packaging/documentation; Nyxia's own source, tests, and prior designs; and the public MIT-licensed Gantry repository at its pinned/merged commits. No external emulator or private runtime source, structs, layouts, shaders, captures, keys, or commercial title data are used or copied. No machine-specific paths, credentials, session IDs, or raw live logs are committed.
