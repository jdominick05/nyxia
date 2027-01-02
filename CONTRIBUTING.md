# Contributing to Nyxia

Welcome! Nyxia is a clean-room, open-source (`AGPL-3.0-or-later`) Xbox Series X|S emulator written in Rust on top of the MIT-licensed [Gantry](https://github.com/jdominick05/gantry) GPU core. Whether you are a player testing builds, a technical writer, a UI designer, or a systems developer, we appreciate your help.

All contributions are licensed under the [GNU AGPL v3.0 or later](LICENSE).

## Ways to Contribute

- **Testing & Bug Reports:** Try `nyxia-pack` or `nyxia-app --smoke --validation` on your hardware and file clear reports via our [Bug Report form](https://github.com/jdominick05/nyxia/issues/new?template=bug_report.yml).
- **Documentation & UX:** Help keep [README.md](README.md), [docs/faq.md](docs/faq.md), and [docs/roadmap.md](docs/roadmap.md) accurate, approachable, and jargon-light for everyday players.
- **Desktop UI (`egui`):** Help design and build the upcoming portable desktop library browser, settings, and input configuration shell.
- **Core Rust, OS & Graphics:** Build out `nyxia-vfs`, `nyxia-os`, and upcoming HLE / D3D12 slices backed by unit tests, integration tests, and `--validation` GPU checks.

Reference docs:
- [README.md](README.md) — player overview, Quick Start, and controls
- [docs/architecture.md](docs/architecture.md) — Hybrid Path C stack and workspace crate boundaries
- [docs/roadmap.md](docs/roadmap.md) — milestone and platform rollout plan
- [docs/szvd-format.md](docs/szvd-format.md) — `.szvd` v1 container specification and `nyxia-pack` CLI examples
- [docs/compatibility.md](docs/compatibility.md) — compatibility status, subsystem gaps, and GPU hardware matrix
- [docs/faq.md](docs/faq.md) — common player and licensing questions
- [SECURITY.md](SECURITY.md) — SLSA Level 3 release verification and vulnerability reporting
- [AGENTS.md](AGENTS.md) — clean-room rules, PR workflow, and visual regression contract

## Build & Verification Gate

### Prerequisites

- **All platforms:** Stable Rust **`1.88+`** (edition 2024), `git` (for fetching public MIT [Gantry](https://github.com/jdominick05/gantry) from GitHub), and a **Vulkan 1.3** driver (`VK_LAYER_KHRONOS_validation` if running with `--validation`).
- **Linux desktop:** `libvulkan1`, `mesa-vulkan-drivers` (or your vendor Vulkan ICD), an X11 or Wayland runtime, and `xdg-desktop-portal` for native file pickers (`vulkan-tools` and `vulkan-validationlayers` are helpful for diagnostics).

### Verification Gate

```bash
cargo fmt --all -- --check
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
cargo check --workspace --all-targets
cargo test --workspace
cargo run --release -p nyxia-app -- --smoke --device 0 --validation
python3 -I tools/privacy_scan.py --self-test
python3 -I tools/privacy_scan.py .
```

Any Vulkan validation error fails `--smoke --validation`. GitHub Actions verifies all four checks (`linux-check`, `windows-check`, `linux-lavapipe`, `privacy`) on every PR.

### Local Run, Diagnostic & Visual-Check Commands

```bash
# Launch the portable egui desktop application
cargo run --release -p nyxia-app

# Launch a .szvd archive or loose title directory directly in the game window
cargo run --release -p nyxia-app -- --launch path/to/title.szvd

# Run the clean-room D3D12 and 3D Temporal GFX10.3 homebrew demos
cargo run --release -p nyxia-app -- --homebrew-demo --validation
cargo run --release -p nyxia-app -- --homebrew-3d-demo --validation

# Diagnostic probes (no guest execution for --audit-imports / --dry-run-boot / --scan-dxil)
cargo run --release -p nyxia-app -- --audit-imports path/to/title.szvd
cargo run --release -p nyxia-app -- --dry-run-boot path/to/title.szvd
cargo run --release -p nyxia-app -- --scan-dxil path/to/title.szvd --spirv-val
cargo run --release -p nyxia-app -- --boot-probe path/to/title.szvd --stage entry --timeout-ms 15000

# Render deterministic UI screenshots and check against golden PNGs
cargo run --release -p nyxia-app -- --dump-ui-png target/visual-actual
python3 -I tools/visual_check.py --golden-dir tests/golden --actual-dir target/visual-actual --diff-dir target/visual-diffs --max-delta 2 --max-mean-delta 0.25
```

### Console Model

By default Nyxia reports an **Xbox Series S** (`"console_model": "SeriesS"` in `nyxia-config.json`, configurable in **Settings -> Graphics & GPU** and applied on the next title start). Switching to **Xbox Series X** (`"SeriesX"`) updates `XSystemGetDeviceType`, `XSystemGetAnalyticsInfo` (`form`), `GlobalMemoryStatusEx` (10 GiB / 7.5 GiB vs. 16 GiB / 12 GiB), and `XMemGetWorkingSetStatistics` (10 GiB vs. 16 GiB) together. Setting `NYXIA_CONSOLE_MODEL=s` or `NYXIA_CONSOLE_MODEL=x` takes precedence over `nyxia-config.json` for CLI and test runs. An unknown `console_model` value in `nyxia-config.json` falls back to `SeriesS` with a warning. A Series S also has one registry value of its own, which a registry file cannot change. Processor counts/affinity masks (8 cores / 16 logical processors on both models) are not changed by this setting.

### Registry Values for the Guest

Apart from the value above, guest registry queries find nothing unless the host names a file with `--guest-registry FILE` or `NYXIA_GUEST_REGISTRY=FILE`. One value per line: `key path|value name|type|data`, where the key path starts with `HKLM`, `HKCU`, `HKCR` or `HKU` and the type is `REG_SZ`, `REG_DWORD`, `REG_QWORD` or `REG_BINARY`. `#` starts a comment line. The log reports how many queries the file answered and how many found nothing.

```text
HKLM\Software\Example Vendor\Example App|Level|REG_DWORD|3
```

## Pull Request Guidelines

1. **Focused scope:** Keep each PR to one clear doc update, bug fix, UI slice, or test suite.
2. **Evidence:** Include `Demo:` (and `Visual:` when touching rendering or UI) plus `Reuses:` / `Removes:` lines per [.github/pull_request_template.md](.github/pull_request_template.md).
3. **Sync docs:** Update `README.md` or `docs/` in the same PR when changing formats, CLI flags, or public traits. Never pin exact test counts in docs.

## Clean-Room & Legal Policy

- **Never** attach or commit title files, ROMs, executables, firmware, keys, shader dumps, or GPU captures.
- **Never** name commercial titles, publishers, or external private runtimes in code, tests, commits, or issues.
- **Never** commit machine paths, credentials, or session IDs (`privacy_scan.py` must return `0 hit(s)`).
- Record any new dependency in [THIRD_PARTY.md](THIRD_PARTY.md).
- An undocumented container layout may be worked out from files you own, layout only and never program code. See the exception in [AGENTS.md](AGENTS.md) and record it in [docs/layout-provenance.md](docs/layout-provenance.md).
