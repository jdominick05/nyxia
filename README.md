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
  <a href="https://github.com/jdominick05/nyxia/attestations"><img src="https://img.shields.io/badge/SLSA-Level%203%20Provenance-10B981?style=flat-square&logo=sigstore&logoColor=white" alt="SLSA Level 3"></a>
</p>

<p align="center">
  <a href="#why-nyxia">Features</a> ·
  <a href="#current-progress">Status</a> ·
  <a href="docs/compatibility.md">Compatibility</a> ·
  <a href="docs/faq.md">FAQ</a> ·
  <a href="docs/roadmap.md">Roadmap</a> ·
  <a href="docs/architecture.md">Architecture</a> ·
  <a href="CONTRIBUTING.md">Contributing</a>
</p>

---

> [!NOTE]
> **Early Development Status:** Nyxia is in active bringup (**Milestone 6G+**) and **cannot boot retail Xbox Series X|S games yet**.
>
> **What works today:** The bundled 10-page **`Nyxia Capability Bench`** (`titles/nyxia-bench.szvd` — compute, 3D raster, textures, temporal upscaling, I/O & audio, BVH ray tracing, DXIL SM 6.0+, FSR 4 / Frame Gen, Xbox GDK / `DirectStorage` / `XAudio2`, and DXIL SM 6.6 `ResourceDescriptorHeap[]` bindless + structured loops/branching), clean-room Win64 PE32+ + D3D12 + GFX10.3/DXIL homebrew demos (`--homebrew-demo`, `--homebrew-3d-demo`), and the Vulkan 1.3 compute proof (`--smoke`) run end-to-end on [Gantry](https://github.com/jdominick05/gantry) with zero Vulkan validation errors, alongside the `.szvd` v1 game archive toolkit (`nyxia-pack`), `--audit-imports` / `--dry-run-boot` diagnostics, and portable `egui` desktop shell (`nyxia-app`). Every future major capability adds a living showcase page to `nyxia-bench.szvd` and hardware-report verification. Follow the [Roadmap](docs/roadmap.md) and [Compatibility Matrix](docs/compatibility.md) as we expand Win32/console HLE and shader coverage.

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
| Core `.szvd` storage & CLI (`nyxia-vfs`, `nyxia-pack`) | ✅ Working | `.szvd` v1 streaming multi-threaded packer, delta overlays & whiteouts, CRC-32C + BLAKE3 Merkle integrity |
| Cross-platform OS layer (`nyxia-os`) | ✅ Working | `HostMemory`, `PageWatch`, `HostClock`, `HostThread`, `HostEvent`/`HostSemaphore`/`HostMutex`/`AddressWaitTable`, `RingBufferAudio` + Windows `winmm` playback, `VirtualInput` + 4-slot Windows XInput polling |
| Console Kernel / OS HLE (`nyxia-hle`) | ✅ Working (6G) | PE32+ loader, recursive `.szvd` DLL loading, delay-load & `.pdata` unwinding, API-Set/UCRT/Win32/GameCore/Winsock2/WinHTTP/MF/Audio DSP HLE, export forwarders, `DllMain` & PE static/dynamic TLS, Win64 threads/sync/heap/XInput, Xbox GDK, `DirectStorage` over `.szvd`, `XAudio2`, recursive import audit & `LaunchPlan` |
| D3D12 & Shader Bridge (`nyxia-d3d12`) | ✅ Working (6F) | Win64 COM D3D12 + DXGI swapchain (`FrameSink`), Gantry RFC 0021 placed resources (`CreateHeap`/`CreatePlacedResource`), `D3D12SerializeRootSignature`, pure-Rust DXBC SM5 → SPIR-V 1.6, clean-room DXIL SM 6.0+/6.6 (structured CFG, loops, phi, textures, samplers, `ResourceDescriptorHeap[]`) → SPIR-V 1.6, `NYXS` GFX10.3 → `gfx10-spv` shader cache |
| Portable `egui` UI & Runtime (`nyxia-app`) | ✅ Working (6G+) | 8 Dark/Light themes, List/Grid cover art, `.szvd` browser & packer, pop-out native OS title windows, bundled 10-page `nyxia-bench.szvd` (100-frame warmed-up median/P95 timing + hardware report copy), `Uncapped/60/120` pacing, GPU-compute Vulkan 1.3 FSR 4 / Frame Gen (15×–36× speedup), `--audit-imports` & `--dry-run-boot`, no-blank-console Windows GUI, and one-click SHA-256-verified in-place updater |

See [docs/roadmap.md](docs/roadmap.md) for the milestone plan and [docs/compatibility.md](docs/compatibility.md) for current compatibility status.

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

## Test Your Hardware (Help Build the GPU Matrix)

Every portable release on the [Releases page](https://github.com/jdominick05/nyxia/releases) ships with the bundled 10-page **`Nyxia Capability Bench`** (`titles/nyxia-bench.szvd`) to test Vulkan 1.3 driver behavior across AMD, NVIDIA, Intel, and Linux GPUs (see the [Verified GPU Matrix](docs/compatibility.md#verified-gpu-hardware-matrix-nyxia-benchszvd)).

- **In the desktop app (2 clicks):** Download and extract the portable archive, run `nyxia-app`, launch **Nyxia Capability Bench**, then click **Run All 10 & Copy Hardware Report** → **Open Hardware Issue**.
- **Using an AI coding agent (source-first, audit-friendly prompt):** Paste the prompt below into Claude Code, Codex, Antigravity, Cursor, or Gemini CLI. It tells the agent to inspect the open-source Rust code and build from source first (or guide you through verifying the SLSA Level 3 portable release yourself if Rust isn't installed):

```text
I want to submit a Vulkan 1.3 GPU hardware compatibility report for the open-source Rust project Nyxia (https://github.com/jdominick05/nyxia).

1. Inspect & run the benchmark (source-first):
   - Clone `https://github.com/jdominick05/nyxia` into a fresh temporary directory and briefly inspect `crates/nyxia-app/src/main.rs` and `crates/nyxia-app/src/bench.rs` to verify it is a benign local Vulkan 1.3 benchmark.
   - If Rust (`cargo`) is installed, build and run from source with `VK_LOADER_LAYERS_DISABLE=~implicit~` (so third-party overlays like Steam/RTSS/OBS/Overwolf don't interfere):
     `cargo run --release -p nyxia-app -- --bench --page all --validation --json-report report.json`
   - If Rust is not installed, walk me through verifying the official SLSA Level 3 attested portable archive on https://github.com/jdominick05/nyxia/releases (`SHA256SUMS.txt` + `gh attestation verify <archive> --repo jdominick05/nyxia`) so I can run the `--bench` command myself and hand you `report.json`.
   - If `--device 0` is an integrated GPU and a discrete GPU is also present, test the discrete GPU too (`--device 1`) or report both.

2. Format a privacy-safe report & file the GitHub issue:
   - Read `report.json` and format it using Nyxia's Hardware Compatibility Report Markdown format:
     - Overall (`PASS`/`FAIL`), Nyxia Version, OS / Arch, GPU Adapter (`vendor:device`), Vulkan API / Driver (plus actual driver string like NVIDIA/Adrenalin/Mesa if available), Validation status (`active` vs `inactive`), Features line, Warmup count, and the 10-page Markdown table (`Page | Status | Size | Frames | Median ms | P95 ms | Median FPS | Val Err | Readback BLAKE3` with 12-char hash prefixes).
   - Double-check the final issue body contains zero usernames, hostnames, local file paths, or private data.
   - Open an issue on `jdominick05/nyxia` titled `[hw-report] <GPU Adapter> (<OS>)` via `gh issue create -R jdominick05/nyxia --title "..." --body-file -` (or, if `gh` isn't logged in, print the ready-to-paste Markdown report and link https://github.com/jdominick05/nyxia/issues/new?template=hardware_report.yml).

3. Clean up: Delete the temporary directory when finished and give me the issue link + a 2-line summary of my PASS/FAIL & FPS results.
```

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

## Verifying Official Releases (SLSA Level 3)

Official portable release archives (`nyxia-<tag>-windows-x86_64.zip` and `nyxia-<tag>-linux-x86_64.tar.gz`) are built on GitHub-hosted runners and signed with **SLSA Build Level 3** provenance attestations. Always verify downloads before running them:

```bash
# 1. Verify SLSA Build Level 3 provenance against this repository (requires GitHub CLI `gh`)
gh attestation verify nyxia-<tag>-windows-x86_64.zip --repo jdominick05/nyxia
gh attestation verify nyxia-<tag>-linux-x86_64.tar.gz --repo jdominick05/nyxia

# 2. Verify SHA-256 checksums against the attested SHA256SUMS.txt
gh attestation verify SHA256SUMS.txt --repo jdominick05/nyxia
sha256sum -c SHA256SUMS.txt --ignore-missing
```

On Windows PowerShell, you can check the SHA-256 hash with `Get-FileHash nyxia-<tag>-windows-x86_64.zip -Algorithm SHA256` and compare it against `SHA256SUMS.txt`. See [SECURITY.md](SECURITY.md) for details.

## Building from Source

### Prerequisites

- **All platforms:** Rust **1.88+**, `git` (for fetching public MIT [Gantry](https://github.com/jdominick05/gantry) from GitHub), and a **Vulkan 1.3** driver (`VK_LAYER_KHRONOS_validation` if running with `--validation`).
- **Linux desktop:** `libvulkan1`, `mesa-vulkan-drivers` (or your vendor Vulkan ICD), an X11 or Wayland runtime, and `xdg-desktop-portal` for native file pickers (`vulkan-tools` and `vulkan-validationlayers` are helpful for diagnostics).

### Build, Test & Smoke Commands

```bash
# Launch the portable egui desktop application
cargo run --release -p nyxia-app

# Run the full test suite across all workspace crates
cargo test --workspace

# Run the end-to-end .szvd + GFX10.3 -> SPIR-V 1.6 + Vulkan 1.3 smoke proof
cargo run --release -p nyxia-app -- --smoke --device 0 --validation

# Run the clean-room D3D12 and 3D Temporal GFX10.3 homebrew demos
cargo run --release -p nyxia-app -- --homebrew-demo --validation
cargo run --release -p nyxia-app -- --homebrew-3d-demo --validation

# Render deterministic UI screenshots and check against golden PNGs
cargo run --release -p nyxia-app -- --dump-ui-png target/visual-actual
python3 -I tools/visual_check.py --golden-dir tests/golden --actual-dir target/visual-actual --diff-dir target/visual-diffs --max-delta 2 --max-mean-delta 0.25
```

For crate boundaries, Mermaid architecture diagrams, and contributor setup, see [docs/architecture.md](docs/architecture.md) and [CONTRIBUTING.md](CONTRIBUTING.md).
