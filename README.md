<p align="center">
  <img src="docs/assets/nyxia-banner.svg" alt="Nyxia — Open-Source Xbox Series X|S Emulator" width="100%">
</p>

<p align="center">
  <strong>A clean-room, open-source Xbox Series X|S (Gen9) emulator focused on portability, space-saving <code>.szvd</code> game storage, and modern Vulkan 1.3 graphics.</strong>
</p>

<p align="center">
  <a href="https://github.com/jdominick05/nyxia/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/jdominick05/nyxia/ci.yml?branch=main&label=CI&style=flat-square&color=10b981" alt="CI Status"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-AGPL--3.0--or--later-10b981?style=flat-square" alt="License: AGPL-3.0-or-later"></a>
  <img src="https://img.shields.io/badge/Status-Early_Development-f59e0b?style=flat-square" alt="Status: Early Development">
  <img src="https://img.shields.io/badge/Platforms-Windows_%7C_Linux_%7C_macOS%2FMobile_planned-0ea5e9?style=flat-square" alt="Platforms">
  <a href="https://github.com/jdominick05/gantry"><img src="https://img.shields.io/badge/GPU_Core-Powered_by_Gantry-10b981?style=flat-square" alt="GPU Core: Powered by Gantry"></a>
</p>

<p align="center">
  <a href="#why-nyxia">Features</a> ·
  <a href="#current-progress">Status</a> ·
  <a href="docs/faq.md">FAQ</a> ·
  <a href="docs/roadmap.md">Roadmap</a> ·
  <a href="docs/architecture.md">Architecture</a> ·
  <a href="CONTRIBUTING.md">Contributing</a>
</p>

---

> [!NOTE]
> **Early Development Status:** Nyxia is in active early bringup and **cannot boot retail Xbox Series X|S games yet**.
>
> **What works today:** The `.szvd` space-saving game archive toolkit (`nyxia-pack`), the cross-platform OS abstraction layer (`nyxia-os`), and an end-to-end Vulkan 1.3 compute proof (`nyxia-app --smoke`) running on top of [Gantry](https://github.com/jdominick05/gantry) with zero Vulkan validation errors. Follow the [Roadmap](docs/roadmap.md) as we build out the `egui` desktop UI, console HLE, and D3D12 graphics bridge.

## Why Nyxia?

- **Portable, Zero-Installer App** — Built to ship as a single portable executable you can drop into any folder and run—no installer wizard, no registry clutter, and easy to carry on an external drive or handheld.
- **Space-Saving `.szvd` Game Library (`nyxia-pack`)** — Like `.rvz` for Dolphin or `.chd` for MAME, `.szvd` (Seekable Zstd Virtual Disk) shrinks massive 50–150+ GB titles without hurting load times:
  - Fast random-access Zstd compression so games stream directly without unpacking first.
  - Automatic zero-block elimination and content-addressed deduplication.
  - Built-in **BLAKE3 Merkle integrity verification** to catch silent disk corruption and bit-rot.
  - **Tiny delta overlays** for title updates, DLC, and mods without duplicating your base game file.
- **Modern Vulkan 1.3 Graphics** — Powered by the MIT-licensed [Gantry](https://github.com/jdominick05/gantry) GPU core (clean-room RDNA2 / GFX10.3 shader compiler + Vulkan 1.3 backend).
- **Cross-Platform Roadmap & `egui` UI** — Windows x86-64 first, Linux (Ubuntu 24.04+ / Steam Deck) verified on every commit in CI, with Windows ARM64EC, macOS Apple Silicon, and Android/iOS planned—paired with a lightweight cross-platform `egui` desktop interface.

## Current Progress

| Area | Status | Notes |
|---|---|---|
| Core `.szvd` storage & CLI (`nyxia-vfs`, `nyxia-pack`) | ✅ Working | Pack, verify, inspect, extract, and create update/mod delta overlays |
| Cross-platform OS layer (`nyxia-os`) | ✅ Working | Host memory & clock backends for Windows & Linux (plus Windows page watch; threading, audio, input & Linux `userfaultfd` planned) |
| Vulkan 1.3 GPU smoke via Gantry (`nyxia-app --smoke`) | ✅ Working | Mounts `.szvd`, compiles GFX10.3 → SPIR-V 1.6, executes on `VkHost` cleanly |
| Portable `egui` UI & Game Library | ✅ Working | Portable desktop shell (`nyxia-app`) with Dark & Light themes, cover art, `.szvd` browser, live packer/delta/verify GUI, and Gantry GPU self-test |
| Console Kernel / OS HLE (`nyxia-hle`) | 🔜 Planned | Clean-room console kernel, threading, audio, input, and storage APIs |
| D3D12 Bridge & First Game Boot (`nyxia-d3d12`) | 🔜 Planned | Command & shader bridge onto Gantry + compatibility tracking |

See [docs/roadmap.md](docs/roadmap.md) for the full milestone and platform rollout plan.

### Desktop UI Preview

<p align="center">
  <img src="docs/assets/nyxia-ui-library.png" alt="Nyxia Portable Game Library UI" width="49%">
  <img src="docs/assets/nyxia-ui-packer.png" alt="Nyxia .szvd Archive & Delta Manager UI" width="49%">
</p>
<p align="center">
  <sub>Nyxia portable <code>egui</code> desktop shell (rendered deterministically in CI with synthetic sample entries — retail games do not boot yet).</sub>
</p>

## Target Hardware Requirements

| Component | Target Specification |
|---|---|
| **Operating System** | **Windows 10/11** (x86-64 primary; ARM64EC planned) · **Linux x86-64** (Ubuntu 24.04+ / SteamOS) · macOS Apple Silicon & mobile planned |
| **CPU** | Modern 64-bit CPU with AVX2 (x86-64) or ARMv8.2+ (via Prism / Rosetta 2 / FEX-Emu on ARM64) |
| **GPU (Vulkan 1.3)** | **Tier 1:** AMD RDNA2 / RDNA3 (RADV / Adrenalin) · **Tier 2:** NVIDIA Turing+ / Intel Arc · *(Mesa `llvmpipe` tested in CI)* |
| **Memory & Storage** | 16 GB+ RAM recommended · NVMe SSD strongly recommended for streaming large titles |

## Using `nyxia-pack` Today

You can already use `nyxia-pack` to archive, verify, and patch legally dumped game folders into compact `.szvd` containers (see [docs/szvd-format.md](docs/szvd-format.md) for the binary specification):

```bash
# Compress a game folder into a single seekable .szvd archive
cargo run --release -p nyxia-pack -- pack ./my_dumped_folder -o game.szvd --chunk-kib 128 --level 6

# Check compression ratio, deduplication savings, and root digest
cargo run --release -p nyxia-pack -- info game.szvd

# Verify the archive against corruption or bit-rot (CRC-32C + BLAKE3 Merkle tree)
cargo run --release -p nyxia-pack -- verify game.szvd

# Create a small delta overlay from an updated folder without copying unchanged data
cargo run --release -p nyxia-pack -- delta --base game.szvd ./updated_folder -o update.szvd
cargo run --release -p nyxia-pack -- verify update.szvd --base game.szvd

# Extract a base archive with one or more stacked delta overlays
cargo run --release -p nyxia-pack -- extract game.szvd --overlay update.szvd -o ./restored_folder
```

## Legal & Clean-Room Policy

- **Bring your own legally dumped game files.** Nyxia does **not** provide games, firmware, keys, or BIOS, and does not include any DRM-bypass or decryption tools.
- **100% clean-room open source.** Nyxia (`AGPL-3.0-or-later`) is built from scratch using public hardware and OS specifications on top of the MIT-licensed [Gantry](https://github.com/jdominick05/gantry) GPU core. Zero code, shaders, keys, or assets are taken from private runtimes or third-party emulators, and piracy is strictly unsupported.

## Building from Source (Developers)

<details>
<summary>Quick build, test, and Vulkan smoke check commands (requires Rust 1.88+)</summary>

```bash
# Launch the portable egui desktop application
cargo run --release -p nyxia-app

# Run the full test suite across all workspace crates
cargo test --workspace

# Run the end-to-end .szvd + GFX10.3 -> SPIR-V 1.6 + Vulkan 1.3 smoke proof
cargo run --release -p nyxia-app -- --smoke --device 0 --validation

# Render deterministic UI screenshots and check against golden PNGs
cargo run --release -p nyxia-app -- --dump-ui-png target/visual-actual
python3 -I tools/visual_check.py --golden-dir tests/golden --actual-dir target/visual-actual --diff-dir target/visual-diffs --max-delta 2 --max-mean-delta 0.25
```

For crate boundaries, Mermaid architecture diagrams, and contributor setup, see [docs/architecture.md](docs/architecture.md) and [CONTRIBUTING.md](CONTRIBUTING.md).

</details>
