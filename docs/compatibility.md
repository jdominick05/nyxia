# Nyxia Compatibility Status

Nyxia is in **early active bringup** (**Milestone 6G+**). Clean-room Win64 PE32+ + D3D12 + GFX10.3/DXIL homebrew executables, Microsoft `DirectX-Graphics-Samples` patterns (`D3D12HelloTriangle`, `D3D12HelloConstBuffers`, `D3D12HelloTexture`), and Xbox GDK / `DirectStorage` / `XAudio2` HLE workloads run live on [Gantry](https://github.com/jdominick05/gantry) `VkHost` with zero Vulkan validation errors, while retail Xbox Series X|S titles are **not yet supported**.

See [docs/roadmap.md](roadmap.md) for the milestone plan and [docs/upscaling.md](upscaling.md) for temporal upscaling and frame pacing details.

---

## Compatibility Tiers

| Tier | Meaning |
|---|---|
| **Playable** | Runs from start to finish with playable performance, working input, and no major rendering or stability blockers. |
| **In-Game** | Enters gameplay beyond menus, but has significant graphical glitches, missing audio/input, crashes, or low performance. |
| **Menus** | Boots into title screens or menus, but fails or hangs when entering gameplay. |
| **Boots** | Loads executable and initializes graphics/OS subsystems, rendering initial frames or diagnostics without full interaction. |
| **Diagnostics Only** | Runs synthetic self-tests or compute/smoke proofs without interactive title presentation. |
| **Nothing** | Fails to load, crashes during startup, or depends on unimplemented kernel/DXIL/D3D12 features. |

---

## Initial Compatibility Matrix

| Target / Workload | Category | Status | Verified Environments | Notes |
|---|---|---|---|---|
| **Bundled `Nyxia Capability Bench`** (`titles/nyxia-bench.szvd`, `--bench`) | Clean-Room Homebrew | **Playable** | AMD RDNA 3/4 (Windows) · NVIDIA Turing/Ada/Blackwell (Windows) · Mesa `llvmpipe` (Ubuntu 24.04 CI / Linux) | 10-page living capability showcase (`compute`, `raster3d`, `textures`, `temporal`, `io`, `bvh-rt`, `dxil-sm6`, `fsr4-fg`, `xbox-gdk`, `dxil-sm66`) with pop-out window, GPU-compute FSR 4/FG, 100-frame warmed-up median/P95 timing, XInput/audio feedback, and `0` validation errors. Every future major capability adds a living showcase page + hardware-report verification. |
| **Built-in D3D12 Homebrew Demo** (`nyxia-app --homebrew-demo`) | Clean-Room Homebrew | **Playable** | AMD RDNA3 (Windows) · Mesa `llvmpipe` (Ubuntu 24.04 CI) | Exercises `nyxia-hle` PE32+ + `nyxia-d3d12` (`ID3D12Device`, `IDXGISwapChain3`, `FrameSink`, `XInput`) with `0` Vulkan validation errors. |
| **Built-in 3D Temporal GFX10.3 Demo** (`nyxia-app --homebrew-3d-demo`) | Clean-Room Homebrew | **Playable** | AMD RDNA3 (Windows) · Mesa `llvmpipe` (Ubuntu 24.04 CI) | Rotating 3D geometry with `GFX10.3 -> SPIR-V 1.6`, depth + motion vectors, and FidelityFX 2.x temporal upscaler seam (`0` Vulkan validation errors). |
| **Gantry GPU Smoke Proof** (`nyxia-app --smoke`) | Diagnostics | **Diagnostics Only** | AMD RDNA3 (Windows) · Mesa `llvmpipe` (Ubuntu 24.04 CI) | Mounts `.szvd` via `LayeredVfs`, verifies BLAKE3 integrity, compiles GFX10.3 compute shader, and verifies exact buffer readback. |
| **Open-Source D3D12 / GDK Bringup (DXBC SM5, DXIL SM 6.0+, Xbox GDK)** | Open-Source Bringup | **In-Game** | AMD RDNA3 (Windows) · Mesa `llvmpipe` (Ubuntu 24.04 CI) | `DirectX-Graphics-Samples` patterns (`D3D12HelloTriangle`, `D3D12HelloConstBuffers`, `D3D12HelloTexture` — DXBC SM5 CBV/SRV/static sampler, `GetCopyableFootprints`, `D3D12_APPEND_ALIGNED_ELEMENT`, `Win32Application`), clean-room DXIL SM 6.0+ → SPIR-V 1.6, and Xbox GDK / `DirectStorage` / `XAudio2` HLE verified end-to-end with `0` Vulkan validation errors. |
| **Retail Xbox Series X|S Titles** | Retail | **Nothing** | — | Broader console kernel/DLL APIs and full retail shader coverage are tracked under milestones 7–16 in [roadmap.md](roadmap.md). |

---

## Verified GPU Hardware Matrix (`nyxia-bench.szvd`)

Community and CI hardware reports verifying the evolving `nyxia-bench.szvd` capability suite (earlier 6-page v1 and 9-page v2 reports noted; 10-page v3 reports now active):

| GPU Adapter | Arch / PCI ID | OS / Driver | Result | Validation | Uncapped FPS Range | FSR 4 Tier Detected | Report |
|---|---|---|---|---|---|---|---|
| **NVIDIA GeForce RTX 4060** | Ada Lovelace (`0x10DE:0x2882`) | Windows 11 · Vulkan 1.3 · Driver `610.88` (`v0.1.0-alpha.5`) | **10/10 PASS** | `0` errors *(active)* | `4,469.3 – 7,524.5 FPS` | Vulkan 1.3 · FSR 4 INT8 Compute Tier | [#159](https://github.com/jdominick05/nyxia/issues/159) |
| **AMD Radeon RX 7900 XTX** | RDNA 3 (`0x1002:0x744C`) | Windows 11 · Adrenalin 26.11.2 (`v0.1.0-alpha.3`) | **9/9 PASS** | `0` errors *(active)* | `44.6 – 3,883.5 FPS` *(1-frame)* | RDNA 3 · INT8 Compute | [#54](https://github.com/jdominick05/nyxia/issues/54) |
| **AMD Radeon RX 9070 XT** | RDNA 4 (`0x1002:0x7550`) | Windows 11 · Vulkan 1.3 | **6/6 PASS** *(v1)* | N/A *(no SDK layer)* | `395 – 4,885 FPS` | RDNA 4 · FP8 Tier | [#38](https://github.com/jdominick05/nyxia/issues/38) |
| **AMD Radeon RX 7900 XTX** | RDNA 3 (`0x1002:0x744C`) | Windows 11 · Adrenalin 26.11.2 | **6/6 PASS** *(v1)* | `0` errors *(active)* | `428 – 1,817 FPS` | RDNA 3 · INT8 Compute | [#31](https://github.com/jdominick05/nyxia/issues/31) |
| **NVIDIA GeForce RTX 5070** | Blackwell (`0x10DE`) | Windows 11 · Driver `621.47` | **6/6 PASS** *(v1)* | N/A *(no SDK layer)* | `460 – 5,774 FPS` | Vulkan 1.3 · INT8 Compute | [#37](https://github.com/jdominick05/nyxia/issues/37) |
| **NVIDIA GeForce RTX 2070** | Turing (`0x10DE:0x1F02`) | Windows 11 · Driver `610.88` | **6/6 PASS** *(v1)* | `0` errors *(active)* | `401 – 1,678 FPS` | Vulkan 1.3 · INT8 Compute | [#34](https://github.com/jdominick05/nyxia/issues/34) |
| **Mesa `llvmpipe` (LLVM 22.1.8)** | Software | Linux · Mesa `26.2.8` | **6/6 PASS** *(v1)* | `inactive (N/A)` | `36.9 – 80.2 FPS` | Software fallback | [#43](https://github.com/jdominick05/nyxia/issues/43) |

> [!NOTE]
> **Tracked Linux Mesa RADV Phoenix (`0x1002:0x15BF`) follow-up:** Alongside the passing Linux Mesa `26.2.8` `llvmpipe` 6/6 software fallback report in [#43](https://github.com/jdominick05/nyxia/issues/43) (`Validation: inactive (N/A)`), Linux Mesa RADV Phoenix (`0x1002:0x15BF`) exposed a Gantry >48-bit buffer device address issue. The canonical 48-bit VA fix landed in Gantry `067f3d9` (`jdominick05/gantry#11`) and is pinned here, awaiting Linux RADV re-verification.
>
> **Cross-generation & cross-vendor determinism:** All 6 v1 pages produced **bit-for-bit identical BLAKE3 hashes** between AMD RDNA 3 ([#31](https://github.com/jdominick05/nyxia/issues/31)) and AMD RDNA 4 ([#38](https://github.com/jdominick05/nyxia/issues/38)), and **all 6 pages matched bit-for-bit** between NVIDIA Turing ([#34](https://github.com/jdominick05/nyxia/issues/34)) and NVIDIA Blackwell ([#37](https://github.com/jdominick05/nyxia/issues/37)). Across AMD and NVIDIA, 4 of 6 v1 pages (`compute`, `raster3d`, `textures`, `io`) match bit-for-bit, with `temporal` and `bvh-rt` differing only by expected FP32 rounding.

---

## Reporting Compatibility Findings

- **GUI (2 clicks):** Launch **Nyxia Capability Bench** inside `nyxia-app`, click **Run All 10 & Copy Hardware Report**, then click **Open Hardware Issue** (or open the [Hardware Compatibility Report template](https://github.com/jdominick05/nyxia/issues/new?template=hardware_report.yml)).
- **Headless CLI:** Run `VK_LOADER_LAYERS_DISABLE=~implicit~ nyxia-app --bench --page all --frames 100 --validation --json-report report.json`.
- **AI Coding Agent (source-first, audit-friendly workflow):** Paste the prompt below into Claude Code, Codex, Antigravity, Cursor, or Gemini CLI. Inspecting and building from source avoids untrusted-binary safety refusals while still producing a verified hardware report:

```text
I want to submit a Vulkan 1.3 GPU hardware compatibility report for the open-source Rust project Nyxia (https://github.com/jdominick05/nyxia).

1. Inspect & run the benchmark (source-first):
   - Clone `https://github.com/jdominick05/nyxia` into a fresh temporary directory and briefly inspect `crates/nyxia-app/src/main.rs` and `crates/nyxia-app/src/bench.rs` to verify it is a benign local Vulkan 1.3 benchmark.
   - If Rust (`cargo`) is installed, build and run from source with `VK_LOADER_LAYERS_DISABLE=~implicit~` (so third-party overlays like Steam/RTSS/OBS/Overwolf don't interfere):
     `cargo run --release -p nyxia-app -- --bench --page all --frames 100 --validation --json-report report.json`
   - If Rust is not installed, walk me through verifying the official SLSA Level 3 attested portable archive on https://github.com/jdominick05/nyxia/releases (`SHA256SUMS.txt` + `gh attestation verify <archive> --repo jdominick05/nyxia`) so I can run the `--bench` command myself and hand you `report.json`.
   - If `--device 0` is an integrated GPU and a discrete GPU is also present, test the discrete GPU too (`--device 1`) or report both.

2. Format a privacy-safe report & file the GitHub issue:
   - Read `report.json` and format it using Nyxia's Hardware Compatibility Report Markdown format:
     - Overall (`PASS`/`FAIL`), Nyxia Version, OS / Arch, GPU Adapter (`vendor:device`), Vulkan API / Driver (plus actual driver string like NVIDIA/Adrenalin/Mesa if available), Validation status (`active` vs `inactive`), Features line, Warmup count, and the 10-page Markdown table (`Page | Status | Size | Frames | Median ms | P95 ms | Median FPS | Val Err | Readback BLAKE3` with 12-char hash prefixes).
   - Double-check the final issue body contains zero usernames, hostnames, local file paths, or private data.
   - Open an issue on `jdominick05/nyxia` titled `[hw-report] <GPU Adapter> (<OS>)` via `gh issue create -R jdominick05/nyxia --title "..." --body-file -` (or, if `gh` isn't logged in, print the ready-to-paste Markdown report and link https://github.com/jdominick05/nyxia/issues/new?template=hardware_report.yml).

3. Clean up: Delete the temporary directory when finished and give me the issue link + a 2-line summary of my PASS/FAIL & FPS results.
```

### Clean-Room Rule
- Only test and report **clean-room homebrew** or **legally dumped user-owned** software.
- Never attach or name commercial game dumps, keys, firmware, or shader captures (see [SECURITY.md](../SECURITY.md) and [docs/faq.md](faq.md)).
