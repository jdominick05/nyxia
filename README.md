<p align="center">
  <img src="docs/assets/nyxia-banner.svg" alt="Nyxia — Open-Source Xbox Series X|S Emulator" width="100%">
</p>

<p align="center">
  <strong>A clean-room, open-source Xbox Series X|S (Gen9) emulator focused on portability, space-saving <code>.szvd</code> game storage, and modern Vulkan 1.3 graphics.</strong>
</p>

<p align="center">
  <a href="https://github.com/jdominick05/nyxia/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/jdominick05/nyxia/ci.yml?branch=main&label=CI&style=flat-square&color=10b981" alt="CI Status"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-AGPL--3.0--or--later-10b981?style=flat-square" alt="License: AGPL-3.0-or-later"></a>
  <a href="https://github.com/jdominick05/nyxia/releases/tag/v0.1.0-alpha.7"><img src="https://img.shields.io/badge/Release-v0.1.0--alpha.7-f59e0b?style=flat-square" alt="Release: v0.1.0-alpha.7"></a>
  <img src="https://img.shields.io/badge/Platforms-Windows_%7C_Linux_%7C_macOS%2FMobile_planned-0ea5e9?style=flat-square" alt="Platforms">
  <a href="https://github.com/jdominick05/gantry"><img src="https://img.shields.io/badge/GPU_Core-Powered_by_Gantry-10b981?style=flat-square" alt="GPU Core: Powered by Gantry"></a>
  <a href="https://github.com/jdominick05/nyxia/attestations"><img src="https://img.shields.io/badge/SLSA-Level%203%20Provenance-10B981?style=flat-square&logo=sigstore&logoColor=white" alt="SLSA Level 3"></a>
</p>

<p align="center">
  <a href="#quick-start">Quick Start</a> ·
  <a href="#in-game-controls">Controls</a> ·
  <a href="#system-requirements">Requirements</a> ·
  <a href="docs/compatibility.md">Compatibility</a> ·
  <a href="docs/faq.md">FAQ</a> ·
  <a href="docs/roadmap.md">Roadmap</a> ·
  <a href="CONTRIBUTING.md">Contributing</a>
</p>

---

> [!NOTE]
> **Pre-Alpha Status (`v0.1.0-alpha.7+`):** Nyxia is in active early development. It can boot an unmodified commercial Xbox Series X|S title on real Vulkan 1.3 GPUs through sign-in, 4K video playback, menus, and live controller or keyboard input with full 2D rendering; **3D world rendering** is the active next milestone. See the [Compatibility Matrix](docs/compatibility.md) and [Roadmap](docs/roadmap.md) for current progress and upcoming milestones.

## Quick Start

1. **Download & Extract:** Grab the latest portable archive (`.zip` for Windows or `.tar.gz` for Linux) from the [Releases page](https://github.com/jdominick05/nyxia/releases) and extract it anywhere—no installer required. *(See [SECURITY.md](SECURITY.md) to verify official release signatures.)*
2. **Launch Nyxia:** Run `nyxia-app` to open the desktop library. Your configuration (`nyxia-config.json`) stays right beside the app, while saves and the shader/pipeline cache default to your system's user data and cache directories (saves can be redirected with `--save-dir` or `NYXIA_SAVE_DIR`).
3. **Add Your Games:** Point Nyxia at your legally dumped Xbox Series X|S game folder or compressed `.szvd` archive.
4. **Play:** Connect a controller (or customize keyboard bindings in **Settings**) and click **Launch**.

> **Tip — Save Disk Space:** Open the built-in **Packer** tab inside `nyxia-app` to compress large game folders into single-file `.szvd` archives (with automatic deduplication, integrity checks, and small update overlays) without needing to extract them to play.

### Desktop UI Preview

<p align="center">
  <img src="docs/assets/nyxia-ui-library.png" alt="Nyxia Portable Game Library UI" width="49%">
  <img src="docs/assets/nyxia-ui-packer.png" alt="Nyxia .szvd Archive & Delta Manager UI" width="49%">
</p>
<p align="center">
  <sub>Nyxia portable desktop shell — Game Library and built-in <code>.szvd</code> Packer.</sub>
</p>

## In-Game Controls

| Shortcut | Action |
|---|---|
| `Shift+Tab` | Toggle the translucent in-game overlay (always releases mouse capture) |
| `F3` | Cycle performance HUD (`Off` → `Minimal` → `Detailed` → `Developer`) |
| `F11` / `Alt+Enter` | Toggle borderless fullscreen |
| `F12` | Capture a native-resolution PNG screenshot to `screenshots/` |
| `Ctrl+Alt` *(configurable)* | Release mouse capture while gameplay is focused |

## System Requirements

| Component | Recommended |
|---|---|
| **Operating System** | **Windows 10/11** (64-bit) or **Linux** (64-bit, Ubuntu 24.04+ / SteamOS) · *macOS & mobile planned* |
| **CPU** | Modern 64-bit processor with AVX2 (x86-64) or ARMv8.2+ |
| **GPU (Vulkan 1.3)** | **Tier 1:** AMD Radeon RX 6000 / 7000 / 9000 series · **Tier 2:** NVIDIA GTX 16 / RTX 20-series+ or Intel Arc |
| **Memory & Storage** | 16 GB+ RAM · NVMe SSD strongly recommended for streaming large titles |

## Test Your GPU

Every release includes the built-in 10-page **Nyxia Capability Bench** so you can verify your Vulkan 1.3 driver and help grow the [Verified GPU Matrix](docs/compatibility.md#verified-gpu-hardware-matrix-nyxia-benchszvd):

1. Open `nyxia-app` and launch **Nyxia Capability Bench**.
2. Click **Run All 10 & Copy Report**, then click **Open Hardware Issue** to share your privacy-safe results.

Want to run the benchmark from the CLI or with an AI coding agent? See [Reporting Compatibility Findings](docs/compatibility.md#reporting-compatibility-findings).

## Legal & Clean-Room

- **Bring your own legally dumped games.** Nyxia does **not** include or link to games, firmware, BIOS, or encryption keys, and contains no DRM-bypass or decryption tools.
- **100% clean-room open source.** Licensed under [AGPL-3.0-or-later](LICENSE) on top of the MIT-licensed [Gantry](https://github.com/jdominick05/gantry) GPU core. Piracy is strictly unsupported.

## For Developers

- [CONTRIBUTING.md](CONTRIBUTING.md) — Building from source, verification gate, diagnostic probes, and UI golden checks.
- [docs/architecture.md](docs/architecture.md) — Emulator stack, crate boundaries, and graphics/caching design.
- [docs/compatibility.md](docs/compatibility.md) — Compatibility tiers, subsystem coverage, and GPU hardware matrix.
- [docs/szvd-format.md](docs/szvd-format.md) — `.szvd` v1 binary specification, chunk cache tuning, and `nyxia-pack` CLI examples.
- [SECURITY.md](SECURITY.md) — Verifying SLSA Level 3 release attestations, SHA-256 checksums, and reporting vulnerabilities.
