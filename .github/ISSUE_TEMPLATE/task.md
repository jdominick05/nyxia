---
name: Roadmap Task / Slice
about: Track a focused implementation slice, VFS feature, OS trait, or runtime module
title: "[task] "
labels: slice
assignees: ""
---

## Goal

<!-- One paragraph: what this change makes true. -->

## Acceptance Criteria

- [ ] Implementation covers the documented behavior and fails closed with a typed error on unsupported shapes.
- [ ] Unit/integration tests and E2E verification (`nyxia-app --smoke --validation`) pass with 0 Vulkan validation errors.
- [ ] Relevant docs (`README.md`, `docs/`, `THIRD_PARTY.md`) are updated in the same PR.

## Verification

```bash
cargo fmt --all -- --check
cargo test --workspace
cargo run --release -p nyxia-app -- --smoke --validation
python3 -I tools/privacy_scan.py .
```

## Out of Scope

<!-- Explicitly list what this task does NOT cover so follow-up work stays clean. -->
