# AGENTS.md

Engineering and workflow guidance for Nyxia (`AGPL-3.0-or-later`).

## Clean-Room & License Wall

Nyxia is strictly **clean-room `AGPL-3.0-or-later`**. It consumes the public MIT-licensed Gantry crates (`gfx10-spv`, `gantry-host-api`, `gantry-host`) at the pinned git revision in `Cargo.toml`/`Cargo.lock` (currently `c3dc82c374db0bd432dd378efc7b7e5704931771`) and public hardware/OS specifications only, with the one exception for file layouts below.

- **Never** copy source files, structs, shaders, captures, or keys from external emulators, private runtimes, or commercial titles, and never take layouts from external emulators or private runtimes.
- **File layouts for interoperability (the one exception).** Where no public description exists, the layout of a data container that a title hands to the runtime may be worked out by looking at files the contributor owns, so that Nyxia can read it. This covers the layout only: offsets, sizes, and the meaning of fields. Program code is never disassembled for it or copied. Record each such layout in [docs/layout-provenance.md](docs/layout-provenance.md): what was observed, how, and what is inference. Nothing from the files (bytes, digests, names) enters the repository, and fixtures stay synthetic.
- **Never** commit game files, firmware, executables, GPU captures, or title names. Use synthetic fixtures and hand-assembled GFX10.3 machine words only.
- **Never** commit machine-specific paths, credentials, or session IDs (`python3 -I tools/privacy_scan.py .` must report `0 hit(s)`).
- Keep all dependencies and provenance documented in `THIRD_PARTY.md`.

## Development Principles

- **Implement behavior, not title-specific workarounds.** Each blocker should produce a reusable, documented implementation of the underlying public contract. Never key behavior to title names, hashes, or game assets.
- **Expand synthetic homebrew tests.** Cover instruction combinations, resource layouts, and API paths using only clean-room synthetic fixtures and public specifications.
- **Enable community compatibility testing.** Let users submit sanitized diagnostic/compatibility reports (public API/slot/HRESULT/fault categories only) without game assets, keys, firmware, title names, paths, addresses, or raw logs.

## Crate Boundaries & Portability

- `nyxia-vfs`: Title virtual filesystem (`TitleVfs`, read-only), `.szvd` v1 container reader/writer (`SzvdReader`), `LooseDirVfs`, `LayeredVfs`, and raw image adapter traits.
- `nyxia-pack`: Thin CLI tool (`pack`, `delta`, `verify`, `info`, `extract`) over `nyxia-vfs`.
- `nyxia-os`: Cross-platform neutral host OS traits (`HostMemory`, `PageWatch`, `HostClock`, `HostThread`, `HostAudio`, `HostInput`, `HostSystemMemory`) with zero Win32 or POSIX types in public signatures, backed by Windows (`windows-sys`), Linux (`libc`), and macOS (`libc`; `PageWatch` stub).
- `nyxia-hle`: PE32+ loader, export registry, VFS module resolution/audit, `KernelContext`, guest TLS/SEH/exception dispatch, UCRT, Win32, GDK, XMem, DirectStorage, XAudio2, WASAPI, and audio DSP shims.
- `nyxia-d3d12`: D3D12/DXGI COM layer (Windows and Xbox origins), descriptor heaps, upload/readback, DXBC/DXIL/NOBC-FSSM shader bridge to SPIR-V, `ShaderCache` (+ zstd disk cache v2), and `SessionHostGpu`.
- `nyxia-app`: Runtime runner, CLI probes, benchmarks, updater, and `eframe`/`egui` GUI integrating `nyxia-vfs`, `nyxia-os`, `nyxia-hle`, `nyxia-d3d12`, `gfx10-spv`, and `gantry-host` (`Arc<dyn HostGpu>` / `Arc<VkHost>`).

Windows is the primary shipping target, with cross-platform trait isolation and Ubuntu 24.04 as the Linux verification floor. Keep thin entry modules (`lib.rs`, `mod.rs`) free of bulk implementation logic.

## Subsystem Learnings

Before editing a subsystem, **read the matching file(s) below**. When a PR uncovers a new architectural constraint, external contract pitfall, or recurring review finding, **update the relevant file** (and delete entries that become obsolete).

| File | Consult before touching |
|---|---|
| [docs/learnings/d3d12.md](docs/learnings/d3d12.md) | `nyxia-d3d12` COM ABI/vtable/sret, resources, formats, descriptors, cmdlists, queues, uploads, `FrameSink`, tracing |
| [docs/learnings/hle.md](docs/learnings/hle.md) | `nyxia-hle`, `nyxia-os`, `nyxia-vfs`, `nyxia-pack`, PE loader, TLS/SEH/VEH, GDK/XMem/audio/networking ABIs |
| [docs/learnings/shaders.md](docs/learnings/shaders.md) | DXIL parsing/lowering, `xbox.*` intrinsics, NOBC/FSSM/`XBCH`, GFX10 ISA, `ShaderCache`, SPIR-V validation |
| [docs/learnings/gantry.md](docs/learnings/gantry.md) | Pinned Gantry (`HostGpu`, `VkHost`, `MockHost`, `gfx10-spv`), retirement, queues, root layouts, pipeline cache |
| [docs/learnings/testing.md](docs/learnings/testing.md) | CI jobs/gaps, visual regression gate, `nyxia-app` GUI/bench/updater, global test state, releases, pin checks |

## Cross-Cutting Pitfalls

- **Trust live code over docs.** `README.md`, `docs/roadmap.md`, `docs/compatibility.md`, and historical `designs/*.md` plans frequently lag landed code; verify capability claims, vtable sizes, and slot counts against `crates/`.
- **Check merged `main` for predecessor context.** A follow-up issue may cite helpers or plans from a just-merged PR absent at an older local `HEAD`; fetch `main` before concluding a symbol is missing.
- **Fresh checkouts cannot use `cargo --offline`.** Fetch the pinned Gantry git dependency first (`cargo fetch --locked`) before building or inspecting `~/.cargo/git/checkouts/gantry-*/<rev>/`.
- **Keep clean-room and privacy discipline strict.** Zero title names, local host paths, private repo references, raw logs, or game RVAs anywhere in code, docs, fixtures, or commit messages.

## Issues, Roles, and Pull Requests

Work is tracked as GitHub issues, one issue per slice:

1. **Planner (0-CPU, read-only):** For non-trivial, semantics-critical, or multi-file slices, write `designs/<slug>-plan.md` with a file-touch matrix, invariants/failure modes, and soundness checklist before coding.
2. **Author (slice worker):** Works in one dedicated branch and worktree (`feat/...`, `fix/...`, `docs/...`, `test/...`), runs the verification gate under the local machine lock, opens a PR with `Closes #N`, live verification results, and `Demo:` / `Visual:` / `Reuses:` / `Removes:` lines. **Workers never merge and never push directly to `main`.**
3. **Reviewer (Pullfrog + 0-CPU read-only):** Pullfrog remains an independent automated reviewer on PRs alongside read-only review emitting `P0` / `P1` / `P2` verdicts bound to the head SHA.
4. **Coordinator:** Watches CI (`gh pr checks <n> --watch`), ensures review threads are resolved (`main-protection` blocks merge while open), squash-merges via `gh pr merge <n> --squash --delete-branch`, and removes merged worktrees/branches immediately.

## Verification Gate

Pass locally before pushing and pass all four CI jobs (`linux-check`, `windows-check`, `linux-lavapipe`, `privacy`):

```bash
cargo fmt --all -- --check
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
cargo check --workspace --all-targets
cargo test --workspace
cargo run --release -p nyxia-app -- --smoke --device 0 --validation
python3 -I tools/privacy_scan.py --self-test
python3 -I tools/privacy_scan.py .
```

**Never pin exact test counts in `AGENTS.md` or `README.md`.** Record live counts only in PR bodies or release notes.

## Visual Regression Contract

When rendering or GUI code changes:

1. Run deterministic headless capture on Mesa `llvmpipe` (`ubuntu-24.04`) with `VK_LAYER_KHRONOS_validation` active (`0` validation errors).
2. Compare against checked-in golden PNGs with explicit tolerances (`tools/visual_check.py`); verify non-blank/zero-NaN behavior separately because `visual_check.py` compares pixels to the golden only.
3. On mismatch, upload diff artifacts from `target/visual-diffs/` (`actions/upload-artifact@v4`); never silently regenerate goldens in CI.
4. Include `Visual: <suite/asset> -> <pass/diff summary>` in the PR body.

## Machine Lock Protocol (Local Workstation)

- Acquire `cpu-heavy.lock` atomically (`mkdir` / exclusive create) before any local `cargo build`/`check`/`test`/`doc`; release in a `finally` block.
- Acquire `heavy.lock` atomically before any local GPU run.
- On Windows, set `VK_LOADER_LAYERS_DISABLE=~implicit~` during validation runs if third-party implicit layers interfere with `VK_LAYER_KHRONOS_validation`.
