# AGENTS.md

Engineering and workflow guidance for Nyxia (`AGPL-3.0-or-later`).

## Clean-Room & License Wall

Nyxia is strictly **clean-room `AGPL-3.0-or-later`**. It consumes the public MIT-licensed Gantry crates (`gfx10-spv`, `gantry-host-api`, `gantry-host`) at a pinned git tag (`v0.1.0-alpha.2`) and public hardware/OS specifications only.

- **Never** copy source files, structs, shaders, captures, keys, or proprietary layouts from external emulators, private runtimes, or commercial titles.
- **Never** commit game files, firmware, executables, GPU captures, or title names. Use synthetic fixtures and hand-assembled GFX10.3 machine words only.
- **Never** commit machine-specific paths, credentials, or session IDs (`python3 -I tools/privacy_scan.py .` must report `0 hit(s)`).
- Keep all dependencies and provenance documented in `THIRD_PARTY.md`.

## Development Principles

- **Implement behavior, not title-specific workarounds.** Each retail blocker should produce a reusable, documented implementation of the underlying contract rather than a special case for one title. Never key behavior to title names, hashes, or game assets.
- **Expand synthetic homebrew tests.** Exercise instruction combinations, resource layouts, and API paths beyond what any single title encounters, using only clean-room synthetic fixtures and public specifications.
- **Enable community compatibility testing.** Let users test their own legally obtained titles locally and submit sanitized diagnostic/compatibility reports (public API/slot/HRESULT/fault categories only) without sharing game assets, keys, firmware, title names, paths, addresses, or raw logs.

## Crate Boundaries & Portability

- `nyxia-vfs`: Title virtual filesystem (`TitleVfs`), `.szvd` v1 container reader/writer, `LooseDirVfs`, `LayeredVfs` (stackable overlays + whiteouts), and raw image adapter traits.
- `nyxia-pack`: CLI tool (`pack`, `delta`, `verify`, `info`, `extract`) over `nyxia-vfs`.
- `nyxia-os`: Cross-platform neutral host OS traits (`HostMemory`, `PageWatch`, `HostClock`, `HostThread`, `HostAudio`, `HostInput`) with zero Win32 or POSIX types in public signatures, backed by Windows (`windows-sys`) and Linux (`libc`) implementations.
- `nyxia-app`: Runtime runner integrating `nyxia-vfs`, `nyxia-os`, `gfx10-spv`, and `gantry-host` (`Box<dyn HostGpu>`).

Windows is the primary shipping target, with cross-platform trait isolation enforced from Slice 1 and Ubuntu 24.04 as the Linux verification floor. Keep thin entry modules (`lib.rs`, `mod.rs`) free of bulk implementation logic; place implementation in cohesive submodules.

## Issues, Roles, and Pull Requests

Work is tracked as GitHub issues, one issue per slice:

1. **Planner (0-CPU, read-only):** For non-trivial, semantics-critical, or multi-file slices, write `designs/<slug>-plan.md` with a file-touch matrix, invariants/failure modes, and formal-soundness checklist before writing code.
2. **Author (slice worker):** Works in one dedicated branch and worktree (`feat/...`, `fix/...`, `docs/...`, `test/...`), runs the full verification gate under the local machine lock, opens a PR with `Closes #N`, live verification results, and `Demo:` / `Visual:` / `Reuses:` / `Removes:` evidence lines. **Workers never merge and never push directly to `main`.**
3. **Reviewer (Pullfrog + 0-CPU read-only):** Automated Pullfrog review runs on PRs alongside independent read-only review emitting `P0` / `P1` / `P2` verdicts bound to the head SHA.
4. **Coordinator:** Watches GitHub-hosted CI (`gh pr checks <n> --watch`), ensures all review threads are resolved (`main-protection` blocks merge while threads remain open), squash-merges via `gh pr merge <n> --squash --delete-branch`, and removes merged worktrees/branches immediately.

## Verification Gate

Every change must pass all checks locally before pushing and pass all four GitHub-hosted CI jobs (`linux-check`, `windows-check`, `linux-lavapipe`, `privacy`):

```bash
cargo fmt --all -- --check
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
cargo check --workspace --all-targets
cargo test --workspace
cargo run --release -p nyxia-app -- --smoke --device 0 --validation
python3 -I tools/privacy_scan.py --self-test
python3 -I tools/privacy_scan.py .
```

**Never pin exact test counts in `AGENTS.md` or `README.md`.** Record live test counts only in PR descriptions or release notes.

## Visual Regression Contract

When rendering or GUI code is added or modified:

1. Run the deterministic headless capture on Mesa `llvmpipe` (`ubuntu-24.04`) with `VK_LAYER_KHRONOS_validation` active (`0` validation errors).
2. Compare rendered frames against checked-in golden PNGs using explicit per-channel and aggregate tolerances plus non-blank/zero-NaN assertions.
3. On mismatch, emit diff artifacts under `target/visual-diffs/` for CI upload (`actions/upload-artifact@v4`); never silently regenerate goldens in CI.
4. Include `Visual: <suite/asset> -> <pass/diff summary>` in the PR body.

## Machine Lock Protocol (Local Workstation)

When running builds or GPU tests on a shared local workstation:

- Acquire `cpu-heavy.lock` atomically (`mkdir` / exclusive creation) before any local `cargo build`, `cargo check`, `cargo test`, or `cargo doc`, and release it in a `finally` block.
- Acquire `heavy.lock` atomically before any local GPU run.
- On Windows, set `VK_LOADER_LAYERS_DISABLE=~implicit~` during validation runs if third-party implicit Vulkan layers interfere with `VK_LAYER_KHRONOS_validation`.
