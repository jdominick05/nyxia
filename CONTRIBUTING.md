# Contributing to Nyxia

Nyxia is an `AGPL-3.0-or-later` clean-room runtime workspace consuming public MIT Gantry (`v0.1.0-alpha.1`). Contributions backed by unit tests, integration tests, and `--validation` GPU checks are welcome.

Reference docs:
- [README.md](README.md) — crate architecture, quickstart, platform roadmap
- [docs/szvd-format.md](docs/szvd-format.md) — `.szvd` v1 container specification
- [AGENTS.md](AGENTS.md) — clean-room rules, PR workflow, visual gate

All contributions are licensed under the [GNU AGPL v3.0 or later](LICENSE).

## Build & Verification Gate

Requires stable Rust **`1.88+`** (edition 2024).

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

1. **Focused scope:** One slice, bug fix, or adversarial test suite per PR.
2. **Evidence:** Include `Demo:` (and `Visual:` when touching rendering or UI) plus `Reuses:` / `Removes:` lines per [.github/pull_request_template.md](.github/pull_request_template.md).
3. **Sync docs:** Update `README.md` or `docs/` in the same PR when changing formats, CLI flags, or public traits. Never pin exact test counts in docs.

## Clean-Room Policy

- **Never** attach or commit title files, ROMs, executables, firmware, shader dumps, or GPU captures.
- **Never** name commercial titles, publishers, or external private runtimes in code, tests, commits, or issues.
- **Never** commit machine paths, credentials, or session IDs (`privacy_scan.py` must return `0 hit(s)`).
- Record any new dependency in [THIRD_PARTY.md](THIRD_PARTY.md).
