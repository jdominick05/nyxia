# Security Policy

Nyxia parses untrusted `.szvd` virtual disk containers, manages OS virtual memory regions, and translates shader binaries through `gfx10-spv` onto a Vulkan 1.3 host (`gantry-host`). Bugs in container bounds checking, decompression limits, integrity verification, or host memory mapping can become memory-safety or denial-of-service vulnerabilities.

## Verifying Official Portable Releases (SLSA Build Level 3)

**Beware of unofficial or trojanized emulator downloads.** Only download prebuilt binaries from the official [GitHub Releases](https://github.com/jdominick05/nyxia/releases) page for `jdominick05/nyxia`.

Every official release archive (`nyxia-<tag>-windows-x86_64.zip` and `nyxia-<tag>-linux-x86_64.tar.gz`) and `SHA256SUMS.txt` is built on GitHub-hosted runners and signed with **SLSA Build Level 3** provenance attestations via `actions/attest-build-provenance`.

Before running any downloaded release binary:

```bash
# 1. Verify SLSA Build Level 3 provenance with GitHub CLI
gh attestation verify nyxia-<tag>-windows-x86_64.zip --repo jdominick05/nyxia
gh attestation verify nyxia-<tag>-linux-x86_64.tar.gz --repo jdominick05/nyxia
gh attestation verify SHA256SUMS.txt --repo jdominick05/nyxia

# 2. Verify the archive SHA-256 checksum matches SHA256SUMS.txt
sha256sum -c SHA256SUMS.txt --ignore-missing
```

On Windows PowerShell:

```powershell
Get-FileHash .\nyxia-<tag>-windows-x86_64.zip -Algorithm SHA256
```

If attestation verification fails or the SHA-256 digest does not match `SHA256SUMS.txt`, **do not execute the binary**.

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
- **`crates/nyxia-hle`**: Malformed PE32+ headers, import/export/TLS bounds checks, and guest path translation in `TitleVfs`.
- **`crates/nyxia-d3d12`**: Win64 COM vtable ABI, DXBC/DXIL/NYXS shader container validation, and resource/heap bounds checks.
- **`crates/nyxia-app`**: Host resource lifetime or bounds validation bugs in runtime orchestration.

**Out of scope:**
- Bugs inside upstream Gantry (`gfx10-spv`, `gantry-host`), Vulkan drivers, or Khronos validation layers (report Gantry issues upstream).

## Response Process

We aim to acknowledge reports within 5 business days, coordinate a fix on `main`, and publish a GitHub Security Advisory. There is no bug bounty program.
