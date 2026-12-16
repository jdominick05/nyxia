# Contributing to Nyxia

Welcome! Nyxia is a clean-room, open-source (`AGPL-3.0-or-later`) Xbox Series X|S emulator written in Rust on top of the MIT-licensed [Gantry](https://github.com/jdominick05/gantry) GPU core. Whether you are a player testing builds, a technical writer, a UI designer, or a systems developer, we appreciate your help.

All contributions are licensed under the [GNU AGPL v3.0 or later](LICENSE).

## Ways to Contribute

- **Testing & Bug Reports:** Try `nyxia-pack` or `nyxia-app --smoke --validation` on your hardware and file clear reports via our [Bug Report form](https://github.com/jdominick05/nyxia/issues/new?template=bug_report.yml).
- **Documentation & UX:** Help keep [README.md](README.md), [docs/faq.md](docs/faq.md), and [docs/roadmap.md](docs/roadmap.md) accurate, approachable, and jargon-light for everyday players.
- **Desktop UI (`egui`):** Help design and build the upcoming portable desktop library browser, settings, and input configuration shell.
- **Core Rust, OS & Graphics:** Build out `nyxia-vfs`, `nyxia-os`, and upcoming HLE / D3D12 slices backed by unit tests, integration tests, and `--validation` GPU checks.

Reference docs:
- [README.md](README.md) — player overview and `nyxia-pack` quickstart
- [docs/architecture.md](docs/architecture.md) — Hybrid Path C stack and workspace crate boundaries
- [docs/roadmap.md](docs/roadmap.md) — milestone and platform rollout plan
- [docs/szvd-format.md](docs/szvd-format.md) — `.szvd` v1 container specification
- [docs/faq.md](docs/faq.md) — common player and licensing questions
- [AGENTS.md](AGENTS.md) — clean-room rules, PR workflow, and visual regression contract

## Build & Verification Gate

Requires stable Rust **`1.88+`** (edition 2024):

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

## Pull Request Guidelines

1. **Focused scope:** Keep each PR to one clear doc update, bug fix, UI slice, or test suite.
2. **Evidence:** Include `Demo:` (and `Visual:` when touching rendering or UI) plus `Reuses:` / `Removes:` lines per [.github/pull_request_template.md](.github/pull_request_template.md).
3. **Sync docs:** Update `README.md` or `docs/` in the same PR when changing formats, CLI flags, or public traits. Never pin exact test counts in docs.

## Clean-Room & Legal Policy

- **Never** attach or commit title files, ROMs, executables, firmware, keys, shader dumps, or GPU captures.
- **Never** name commercial titles, publishers, or external private runtimes in code, tests, commits, or issues.
- **Never** commit machine paths, credentials, or session IDs (`privacy_scan.py` must return `0 hit(s)`).
- Record any new dependency in [THIRD_PARTY.md](THIRD_PARTY.md).
