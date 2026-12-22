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
> **Pre-Alpha Status (`v0.1.0-alpha.7+`):** Nyxia now boots an **unmodified commercial Xbox Series X|S title on real Vulkan 1.3 hardware with full 2D rendering parity** — progressing through the account sign-in prompt, 4K video playback, interactive setup and menu UI, live controller/keyboard input, and initial level/asset streaming. **3D world initialization and rendering** are the active **`v0.1.0-alpha.8`** milestone.
>
> **What works today:**
> - **Retail title boot & 2D presentation (`v0.1.0-alpha.7+`):** Offline local user profile (`Nyxia User`), full offline GDK provider suite (`XUser`, `XAsync`, composite `XTaskQueue`, `XNetworking`, `XGameSave`, `XPersistentLocalStorage`, `XPackage`, `XStore`, `XDisplay`, `XSpeechSynthesizer`), sandboxed writable console virtual drives (`settings:`, `t:`, `p:`, `pls:`), `XMem` physical-page backing/aliasing, `IDStorageFactoryX2` / `IDStorageQueueX` (zlib + physical-page transfers), clean-room AMD GFX10/RDNA2 swizzle detiling (`SW_256B` / `SW_4KB` / `SW_64KB`, 2D thin + 3D thick), inline static sampler lowering, 16-byte CBV stride, VS `ISGN`/`ISG1` semantic matching, and zero-copy UMA slabs with pooled dynamic staging uploads.
> - **Chrome-free game window & warm-boot caching:** Direct pop-out window (`--launch`), GPU-resident Vulkan swapchain presentation (`NativeSwapchainPresenter` with async readback fallback when overlays/screenshots are active), startup shader/pipeline progress screen, 3-tier `F3` performance HUD, `Shift+Tab` in-game overlay, `F11`/`Alt+Enter` borderless fullscreen, `F12` PNG screenshots, configurable keyboard-to-gamepad input mapping + live `IGameInput` support, compressed `.spvcache` v3 disk cache (with negative/budget entries, 30 s checkpoints, and Settings cache management), and `VkPipelineCache` persistence.
> - **Diagnostics, bench & storage toolkit:** Bundled 10-page **`Nyxia Capability Bench`** (`titles/nyxia-bench.szvd`), clean-room Win64 PE32+ + D3D12 + GFX10.3/DXIL demos (`--homebrew-demo`, `--homebrew-3d-demo`), Vulkan 1.3 compute smoke proof (`--smoke`), `.szvd` v1 archive toolkit (`nyxia-pack`), `--audit-imports` / `--dry-run-boot` / `--boot-probe` / `--scan-dxil`, and the portable `egui` desktop shell (`nyxia-app`).
>
> Follow the [Roadmap](docs/roadmap.md) and [Compatibility Matrix](docs/compatibility.md) as we advance into 3D rendering, BCPack texture decompression, and broader title support.

## Why Nyxia?

- **Portable, Zero-Installer App** — Built to ship as a single portable executable you can drop into any folder and run—no installer wizard, no registry clutter, and easy to carry on an external drive or handheld.
- **Space-Saving `.szvd` Game Library (`nyxia-pack`)** — Like `.rvz` for Dolphin or `.chd` for MAME, `.szvd` (Seekable Zstd Virtual Disk) shrinks massive 50–150+ GB titles without hurting load times:
  - Fast random-access Zstd compression backed by a bounded `384 MiB` per-reader chunk cache (tunable via `NYXIA_VFS_CHUNK_CACHE_MB`).
  - Automatic zero-block elimination and content-addressed deduplication.
  - Built-in **BLAKE3 Merkle integrity verification** to catch silent disk corruption and bit-rot.
  - **Tiny delta overlays** for title updates, DLC, and mods without duplicating your base game file.
- **Modern Vulkan 1.3 Graphics** — Powered by the MIT-licensed [Gantry](https://github.com/jdominick05/gantry) GPU core (clean-room RDNA2 / GFX10.3 shader compiler + Vulkan 1.3 backend).
- **Cross-Platform Roadmap & `egui` UI** — Windows x86-64 first, Linux (Ubuntu 24.04+ / Steam Deck) verified on every commit in CI, with Windows ARM64EC, macOS Apple Silicon, and Android/iOS planned—paired with a lightweight cross-platform `egui` desktop interface.

## Current Progress

| Area | Status | Notes |
|---|---|---|
| Core `.szvd` storage & CLI (`nyxia-vfs`, `nyxia-pack`) | ✅ Working | `.szvd` v1 streaming multi-threaded packer, delta overlays & whiteouts, CRC-32C + BLAKE3 Merkle integrity, `384 MiB` default single-flight chunk cache (`NYXIA_VFS_CHUNK_CACHE_MB`) |
| Cross-platform OS layer (`nyxia-os`) | ✅ Working | `HostMemory`, physical backing sections, `PageWatch`, `HostClock`, `HostThread`, `HostEvent`/`HostSemaphore`/`HostMutex`/`AddressWaitTable`, `RingBufferAudio` + Windows `winmm` playback, `VirtualInput` + 4-slot Windows XInput polling |
| Console Kernel / OS HLE (`nyxia-hle`) | ✅ Working (`alpha.7+`) | PE32+ loader, recursive `.szvd` DLL loading, delay-load & `.pdata`/VEH unwinding, API-Set/UCRT/Win32/GameCore/Winsock2/WinHTTP/MF/WinRT/ETW HLE, full offline GDK provider suite (`XUser`, `XAsync`, composite `XTaskQueue`, `XNetworking`, `XGameSave`, `XPersistentLocalStorage`, `XPackage`, `XStore`, `XDisplay`, `XSpeechSynthesizer`), sandboxed writable drives (`settings:`, `t:`, `p:`, `pls:`), `XMem` physical-page backing/aliasing, `xg_xs` packed-tail-first tiling, live `IGameInput`, `IDStorageFactoryX2`/`IDStorageQueueX` (zlib + physical pages; BCPack pending), `XAudio2`, WASAPI Spatial Audio, headless `XApu` completion queue |
| D3D12.X & Shader Bridge (`nyxia-d3d12`) | ✅ Working (2D parity) | Win64 COM D3D12 + Xbox `D3D12X` extensions (`UpdatePageMappingsX` slot 31, `CopyMemoryToMemoryX` slot 62, Enhanced Barriers slot 146, bottom-of-pipe writes/waits), DXGI swapchain & GPU-resident `NativeSwapchainPresenter`, Gantry RFC 0021 placed resources, non-XOR GFX10/RDNA2 swizzle detiling (`SW_256B`/`SW_4KB`/`SW_64KB`, 2D thin + 3D thick), inline static sampler lowering, 16-byte CBV stride, VS `ISGN`/`ISG1` semantic matching, UMA slabs + pooled dynamic staging uploads, DXBC SM5, DXIL SM 6.0+/6.6 (`ResourceDescriptorHeap[]`), `NOBC`/`XBCH` v3/`FSSM` → `gfx10-spv`, and `.spvcache` v3 compressed disk cache |
| Portable `egui` UI & Runtime (`nyxia-app`) | ✅ Working (`alpha.7+`) | Chrome-free pop-out game window (`--launch`), startup shader/pipeline progress screen, 3-tier `F3` perf HUD (`Minimal`/`Detailed`/`Developer`), `Shift+Tab` in-game overlay, `F11`/`Alt+Enter` borderless fullscreen, `F12` PNG screenshots, window persistence, configurable offline user profile (`Nyxia User`) & keyboard-to-gamepad mapping, `VkPipelineCache` + `.spvcache` v3 persistence with Settings cache controls, 8 Dark/Light themes, 10-page `nyxia-bench.szvd`, `--audit-imports`/`--dry-run-boot`/`--boot-probe`/`--scan-dxil`, and SHA-256-verified in-place updater |

See [docs/roadmap.md](docs/roadmap.md) for the milestone plan and [docs/compatibility.md](docs/compatibility.md) for current compatibility status and known gaps.

### Desktop UI Preview

<p align="center">
  <img src="docs/assets/nyxia-ui-library.png" alt="Nyxia Portable Game Library UI" width="49%">
  <img src="docs/assets/nyxia-ui-packer.png" alt="Nyxia .szvd Archive & Delta Manager UI" width="49%">
</p>
<p align="center">
  <sub>Nyxia portable <code>egui</code> desktop shell (rendered deterministically in CI with synthetic sample entries).</sub>
</p>

## Game Window Controls

When running a title in the pop-out game window (via the Library **Launch** button or `nyxia-app --launch <path>`):

| Shortcut | Action |
|---|---|
| `Shift+Tab` | Toggle the translucent in-game overlay (always releases mouse capture) |
| `F3` | Cycle performance HUD tier (`Off` → `Minimal` → `Detailed` → `Developer`) |
| `F11` / `Alt+Enter` | Toggle borderless fullscreen |
| `F12` | Capture a native-resolution PNG screenshot to portable `screenshots/` |
| `Ctrl+Alt` *(configurable)* | Release mouse capture while gameplay is focused |

## Target Hardware Requirements

| Component | Target Specification |
|---|---|
| **Operating System** | **Windows 10/11** (x86-64 primary; ARM64EC planned) · **Linux x86-64** (Ubuntu 24.04+ / SteamOS) · macOS Apple Silicon & mobile planned |
| **CPU** | Modern 64-bit CPU with AVX2 (x86-64) or ARMv8.2+ (via Prism / Rosetta 2 / FEX-Emu on ARM64) |
| **GPU (Vulkan 1.3)** | **Tier 1:** AMD RDNA2 / RDNA3 / RDNA4 (RADV / Adrenalin) · **Tier 2:** NVIDIA Turing+ / Intel Arc · *(Mesa `llvmpipe` tested in CI)* |
| **Memory & Storage** | 16 GB+ RAM recommended · NVMe SSD strongly recommended for streaming large titles |

## Test Your Hardware (Help Build the GPU Matrix)

Every portable release on the [Releases page](https://github.com/jdominick05/nyxia/releases) (latest: [`v0.1.0-alpha.7`](https://github.com/jdominick05/nyxia/releases/tag/v0.1.0-alpha.7)) ships with the bundled 10-page **`Nyxia Capability Bench`** (`titles/nyxia-bench.szvd`) to test Vulkan 1.3 driver behavior across AMD, NVIDIA, Intel, and Linux GPUs (see the [Verified GPU Matrix](docs/compatibility.md#verified-gpu-hardware-matrix-nyxia-benchszvd)).

- **In the desktop app (2 clicks):** Download and extract the portable archive, run `nyxia-app`, launch **Nyxia Capability Bench**, then click **Run All 10 & Copy Hardware Report** → **Open Hardware Issue**.
- **Using an AI coding agent (source-first, audit-friendly prompt):** Paste the prompt below into Claude Code, Codex, Antigravity, Cursor, or Gemini CLI. It tells the agent to inspect the open-source Rust code and build from source first (or guide you through verifying the SLSA Level 3 portable release yourself if Rust isn't installed):

```text
I want to submit a Vulkan 1.3 GPU hardware compatibility report for the open-source Rust project Nyxia (https://github.com/jdominick05/nyxia).

1. Inspect & run the benchmark (source-first):
   - Clone `https://github.com/jdominick05/nyxia` into a fresh temporary directory and briefly inspect `crates/nyxia-app/src/main.rs` and `crates/nyxia-app/src/bench/mod.rs` to verify it is a benign local Vulkan 1.3 benchmark.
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

You can use `nyxia-pack` to archive, verify, and patch legally dumped game folders into compact `.szvd` containers (see [docs/szvd-format.md](docs/szvd-format.md) for the binary specification):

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

### Build, Test & Diagnostic Commands

```bash
# Launch the portable egui desktop application
cargo run --release -p nyxia-app

# Launch a .szvd archive or loose title directory directly in the game window
cargo run --release -p nyxia-app -- --launch path/to/title.szvd

# Run the full test suite across all workspace crates
cargo test --workspace

# Run the end-to-end .szvd + GFX10.3 -> SPIR-V 1.6 + Vulkan 1.3 smoke proof
cargo run --release -p nyxia-app -- --smoke --device 0 --validation

# Run the clean-room D3D12 and 3D Temporal GFX10.3 homebrew demos
cargo run --release -p nyxia-app -- --homebrew-demo --validation
cargo run --release -p nyxia-app -- --homebrew-3d-demo --validation

# Diagnostic probes (no guest execution for --audit-imports / --dry-run-boot / --scan-dxil)
cargo run --release -p nyxia-app -- --audit-imports path/to/title.szvd
cargo run --release -p nyxia-app -- --dry-run-boot path/to/title.szvd
cargo run --release -p nyxia-app -- --scan-dxil path/to/title.szvd --spirv-val
cargo run --release -p nyxia-app -- --boot-probe path/to/title.szvd --stage entry --timeout-ms 15000

# Render deterministic UI screenshots and check against golden PNGs
cargo run --release -p nyxia-app -- --dump-ui-png target/visual-actual
python3 -I tools/visual_check.py --golden-dir tests/golden --actual-dir target/visual-actual --diff-dir target/visual-diffs --max-delta 2 --max-mean-delta 0.25
```

For crate boundaries, Mermaid architecture diagrams, and contributor setup, see [docs/architecture.md](docs/architecture.md) and [CONTRIBUTING.md](CONTRIBUTING.md).
