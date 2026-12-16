Closes #

## What changed

<!-- One paragraph. -->

## Evidence

```
Demo: cargo run --release -p nyxia-app -- --smoke --validation -> <RESULT>
Visual: <GOLDEN_OR_PNG_ASSET -> PASS/DIFF_SUMMARY>   # required when touching rendering or UI
Reuses: <WHAT_IT_EXTENDS; for "nothing existing", the terms and paths searched>
Removes: <WHAT_WAS_DELETED_OR_SHORTENED; or "nothing" + why>
```

## Verification

- [ ] `cargo test --workspace` = <LIVE_COUNTS_ON_HEAD> (record live counts here; never pin them in `AGENTS.md` or `README.md`)
- [ ] `cargo run --release -p nyxia-app -- --smoke --validation` exits 0 with 0 validation errors
- [ ] `cargo fmt --all -- --check`
- [ ] `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps`
- [ ] Every new E2E demo or visual regression check is wired into CI

## Review & Gate (Pullfrog + ruleset)

- [ ] GitHub-hosted CI checks pass on the head commit (`gh pr checks <n> --watch`)
- [ ] Pullfrog review evaluated the head commit; every finding fixed with a test or refused with a reason
- [ ] A "Reuses: nothing existing" claim names the search terms and paths
- [ ] Every review thread resolved (`main-protection` requires 0 unresolved threads)
- [ ] Clean-room & privacy check green (`python3 -I tools/privacy_scan.py .`)
