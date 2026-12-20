# Plan — Native ARM host compile of Nyxia (guest execution stays x86-64)

- Role: planner artifact written before multi-file implementation.
- Base: `main` at `8582d70`.
- Host goal: native `aarch64-apple-darwin` `cargo build --release -p nyxia-app`.
- Non-goal: running AMD64 guest PE32+ code on an ARM process. No interpreter, JIT, or translator.

## 1. Goal and invariants

Make the workspace compile and produce a native ARM `nyxia-app` binary while guest execution remains exactly the current x86-64 path.

Invariants:

- **I1 Guest ISA:** Xbox/guest images stay PE32+ AMD64. PE machine checks, Win64 guest calling convention, and the x86-64 execution path are unchanged on x86-64 hosts.
- **I2 x86-64 ABI:** every guest-facing thunk, COM vtable slot, transmute, and function-pointer type remains `extern "win64"` when `target_arch = "x86_64"`. Do not replace `"win64"` with `"C"` on x86-64.
- **I3 ARM stand-in:** `extern "win64"` is not a supported ABI on aarch64 (`E0570`). On non-x86_64 hosts the same source expands to a compile-only `extern "C"` stand-in so the crates typecheck. Those stand-in addresses are never used as guest IAT/COM thunks because guest jumps are refused.
- **I4 Refuse guest jumps:** on non-x86_64 hosts, every path that transmutes mapped AMD64 bytes to a function pointer and calls them returns a clear error. `--stage entry` keeps its existing refusal. `--stage init` (DllMain / TLS callbacks) is also refused. `--stage map`, import audit, and host-only GPU/UI paths may run.
- **I5 No translator:** do not add an interpreter, JIT, Prism/FEX bridge, or ARM guest backend.
- **I6 MSRV/toolchain:** keep egui 0.38; if the environment rustc is older than egui's 1.95 requirement, select a newer installed stable. Do not downgrade egui.

## 2. Design

### 2.1 Guest ABI macros

Add identical `macro_rules` modules to `nyxia-hle` and `nyxia-d3d12`, and re-export the macros from each crate root (`#[macro_use]`).

- `nyxia_guest_fn_ptr!` — type position. Input keeps the source spelling `unsafe extern "win64" fn(...)`.  
  - x86_64: expands to `unsafe extern "win64" fn(...)`.  
  - other: expands to `unsafe extern "C" fn(...)`.
- `nyxia_guest_fn!` — function items, including optional `unsafe` and visibility. Same ABI selection. Bodies are not duplicated by hand; the macro emits one cfg arm.

`nyxia-app` depends on both crates and invokes the macros from those crates for its few guest-ABI sites.

`crates/nyxia-d3d12/tests/com_vtable_abi_guard.rs` continues to scan for `extern "win64" fn` because the macro *input* retains that spelling. The guard must also accept the macro-wrapped form. Update `MIN_EXPECTED_*` only if discovery would otherwise false-fail.

Internal `macro_rules` that currently emit `unsafe extern "win64" fn $name` must emit `nyxia_guest_fn!` items (or cfg-selected ABIs) so ARM expansion does not reintroduce `win64`.

The sole `unsafe extern "win64" { nyxia_hle_setjmp / longjmp }` block stays `#[cfg(target_arch = "x86_64")]` (callers already are).

`nyxia-os` tests that transmute x86-64 machine code remain `cfg(target_arch = "x86_64")`.

### 2.2 Guest-jump refusal

Add `HleError::GuestExecutionRequiresX86_64` with a stable message: `native x86-64 guest execution requires an x86-64 host`.

Refuse before transmute/call in:

- `LoadedImage::call_entry_u64`
- `LoadedImage::call_entry_u64_catching_faults`
- `LoadedImage::call_dll_main`
- `tls::run_tls_callbacks`
- `KernelContext::create_thread`
- threadpool / UCRT / user32 / exception-dispatch / gamecore / win32 paths that transmute guest code addresses and call them

`--stage init` in `boot_cli.rs` gets the same non-x86_64 `bail!` treatment as `--stage entry`. Runtime guest launch already goes through `call_entry_u64_catching_faults`.

Host-to-host Rust calls of HLE/COM functions on ARM use the C stand-in on both sides, which is valid for Nyxia's own tests that invoke thunks directly. Tests that execute guest x86-64 machine code stay x86_64-only (`#![cfg(target_arch = "x86_64")]` or per-test cfg).

### 2.3 App wiring

- Native ARM `nyxia-app` must link.
- `--smoke` / homebrew / bench are host GPU paths and may run if Vulkan is present; they are not guest-title execution.
- Updater assets remain x86_64-only; no ARM release packaging in this slice.
- Do not claim the ARM binary can run guest titles.

## 3. File-touch matrix

| Path | Change | Must not change |
|---|---|---|
| `designs/native-arm-host-build-plan.md` | This plan | — |
| `crates/nyxia-hle/src/guest_abi.rs` (new) | ABI macros | — |
| `crates/nyxia-d3d12/src/guest_abi.rs` (new) | ABI macros | — |
| `crates/nyxia-hle/src/**/*.rs`, d3d12 src, app src with `extern "win64"` | Wrap ABI sites in macros; keep `"win64"` in macro input | Function bodies, vtable layouts, slot order |
| `crates/nyxia-hle/src/error.rs` | New error variant | Existing variants |
| `crates/nyxia-hle` guest-jump sites listed in §2.2 | Early refuse on non-x86_64 | x86_64 control flow |
| `crates/nyxia-app/src/boot_cli.rs` | Refuse `--stage init` on non-x86_64 | Map stage; x86_64 init/entry |
| Integration tests with `extern "win64"` | Macro wrap and/or x86_64 cfg for guest-code tests | x86_64 assertions |
| `crates/nyxia-d3d12/tests/com_vtable_abi_guard.rs` | Recognize macro-wrapped slots | sret rules |
| `Cargo.toml` / egui | Unchanged unless compile requires a rustc newer than 1.94 | Do not downgrade egui |

Out of scope: Windows ARM64EC, Prism, FEX, MAP_JIT guest execute, 16 KiB guest-page semantics, ARM updater assets, changing `IMAGE_FILE_MACHINE_AMD64`.

## 4. Failure modes

| Condition | Prevention |
|---|---|
| ARM binary calls guest entry with C ABI | Refuse before transmute |
| x86_64 accidentally compiled as `"C"` | Macros expand to `"win64"` iff `target_arch = "x86_64"`; x86_64 `--target` check |
| COM sret slots rewritten incorrectly | Keep signatures; ABI guard still scans `"win64"` |
| Guest tests SIGILL on ARM | cfg-gate machine-code execution tests |
| egui/rustc 1.94 | Select newer stable already installed in the environment |

## 5. Verification (this Mac)

```bash
# after selecting rustc >= 1.95
cargo fmt --all -- --check
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
cargo check --workspace --all-targets
cargo test --workspace
cargo build --release -p nyxia-app
file target/release/nyxia-app   # expect arm64
python3 -I tools/privacy_scan.py --self-test
python3 -I tools/privacy_scan.py .
# optional host GPU smoke if Vulkan is available; not guest execution
# x86_64 ABI preservation:
cargo check -p nyxia-hle --target x86_64-apple-darwin
```

`--stage entry` / guest launch on the ARM binary must fail with the x86-64 host error. Do not treat a successful ARM `--smoke` as guest-title support.

## 6. Clean-room provenance

Public Rust ABI documentation (`extern "win64"` is x86_64-only), Microsoft x64 calling convention (unchanged on x86_64), and Nyxia's own source. No external emulator sources, title names, or guest binaries.
