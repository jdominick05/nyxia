# Security Policy

Nyxia parses untrusted `.szvd` virtual disk containers, manages OS virtual memory regions, and translates shader binaries through `gfx10-spv` onto a Vulkan 1.3 host (`gantry-host`). Bugs in container bounds checking, decompression limits, integrity verification, or host memory mapping can become memory-safety or denial-of-service vulnerabilities.

## Supported Versions

| Version | Supported |
|---|---|
| `0.1.0` / `main` | Yes (best-effort fixes on `main`) |
| Older commits / forks | No |

## Reporting a Vulnerability

**Do not open a public GitHub issue for a security vulnerability.**

Use GitHub private vulnerability reporting (**Security -> Advisories -> Report a vulnerability**):

`https://github.com/jdominick05/nyxia/security/advisories/new`

Include:
- Commit SHA and platform (OS, architecture, GPU, Vulkan driver);
- Attacker-controlled input and security impact;
- Minimal synthetic reproduction (e.g., crafted `.szvd` bytes, CLI invocation, or hand-assembled GFX10.3 words);
- Expected vs. actual behavior and any `[validation]` output.

**Clean-room rule:** Never attach commercial title files, firmware, shader dumps, or GPU captures, and never name commercial titles.

## Scope

**In scope:**
- **`crates/nyxia-vfs` & `crates/nyxia-pack`**: Malformed `.szvd` headers/footers, integer overflows in chunk offsets/sizes, path traversal in manifest paths, compression bombs, or bypassed BLAKE3/CRC-32C integrity checks.
- **`crates/nyxia-os`**: Unsafe FFI memory lifecycle issues in `HostMemory` / `PageWatch` implementations.
- **`crates/nyxia-app`**: Host resource lifetime or bounds validation bugs in runtime orchestration.

**Out of scope:**
- Bugs inside upstream Gantry (`gfx10-spv`, `gantry-host`), Vulkan drivers, or Khronos validation layers (report Gantry issues upstream).

## Response Process

We aim to acknowledge reports within 5 business days, coordinate a fix on `main`, and publish a GitHub Security Advisory. There is no bug bounty program.
