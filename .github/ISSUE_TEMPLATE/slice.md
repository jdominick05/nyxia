## Goal

<!-- One paragraph: what this slice makes true. -->

## Acceptance

- [ ] The behavior is implemented, or the shape is refused with a named error.
- [ ] A test, E2E demo, or visual PNG regression check proves it.
- [ ] Any new E2E demo or visual regression case is wired into GitHub-hosted CI.
- [ ] Relevant docs are updated (never pin exact test counts in `AGENTS.md` or `README.md`; record live counts in the PR body only).

## Verification

```bash
cargo fmt --all -- --check
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
cargo test --workspace
cargo run --release -p nyxia-app -- --smoke --validation
python3 -I tools/privacy_scan.py .
```

## Out of scope

<!-- What this issue deliberately does not do, so the next one is clear. -->
