# Nyxia Compatibility Status

Nyxia is in **early active bringup** (**Milestone 4B+**). Clean-room Win64 PE32+ + D3D12 + GFX10.3 homebrew executables boot and render live on [Gantry](https://github.com/jdominick05/gantry) `VkHost` with zero Vulkan validation errors, while retail Xbox Series X|S titles are **not yet supported**.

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
| **Bundled `Nyxia Capability Bench`** (`titles/nyxia-bench.szvd`, `--bench`) | Clean-Room Homebrew | **Playable** | AMD RDNA3 (Windows) · NVIDIA Turing (Windows) · Mesa `llvmpipe` (Ubuntu 24.04 CI) | 6-page GFX10.3/Vulkan 1.3 hardware test suite (`compute`, `raster3d`, `textures`, `temporal`, `io`, `bvh-rt`) with pop-out window, XInput/audio feedback, and `0` validation errors. |
| **Built-in D3D12 Homebrew Demo** (`nyxia-app --homebrew-demo`) | Clean-Room Homebrew | **Playable** | AMD RDNA3 (Windows) · Mesa `llvmpipe` (Ubuntu 24.04 CI) | Exercises `nyxia-hle` PE32+ + `nyxia-d3d12` (`ID3D12Device`, `IDXGISwapChain3`, `FrameSink`, `XInput`) with `0` Vulkan validation errors. |
| **Built-in 3D Temporal GFX10.3 Demo** (`nyxia-app --homebrew-3d-demo`) | Clean-Room Homebrew | **Playable** | AMD RDNA3 (Windows) · Mesa `llvmpipe` (Ubuntu 24.04 CI) | Rotating 3D geometry with `GFX10.3 -> SPIR-V 1.6`, depth + motion vectors, and FidelityFX 2.x temporal upscaler seam (`0` Vulkan validation errors). |
| **Gantry GPU Smoke Proof** (`nyxia-app --smoke`) | Diagnostics | **Diagnostics Only** | AMD RDNA3 (Windows) · Mesa `llvmpipe` (Ubuntu 24.04 CI) | Mounts `.szvd` via `LayeredVfs`, verifies BLAKE3 integrity, compiles GFX10.3 compute shader, and verifies exact buffer readback. |
| **Open-Source D3D12 / GDK Bringup (DXBC SM5)** | Open-Source Bringup | **Boots** | Windows x86-64 · Linux `llvmpipe` | Pure-Rust DXBC SM5 → SPIR-V 1.6 triangle path and `D3D12SerializeRootSignature` verified; broader Win32/CRT/D3D12 coverage in active bringup. |
| **DXIL Shaders & Retail Xbox Series X|S Titles** | Retail / DXIL | **Nothing** | — | DXIL container detection is implemented; full DXIL translation and broader console kernel/DLL APIs are tracked under Milestone 4C+. |

---

## Verified GPU Hardware Matrix (`nyxia-bench.szvd`)

Community and CI hardware reports verifying the 6-page GFX10.3 → SPIR-V 1.6 + Vulkan 1.3 capability suite:

| GPU Adapter | PCI ID | OS / Driver | Result (6 Pages) | Val Errors | Uncapped FPS Range | FSR 4 Tier Detected | Report |
|---|---|---|---|---:|---|---|---|
| **AMD Radeon RX 7900 XTX** | `0x1002:0x744C` | Windows 11 · Adrenalin 26.11.2 | **6/6 PASS** | `0` | `428 – 1,817 FPS` | RDNA 3 · INT8 Compute | [#31](https://github.com/jdominick05/nyxia/issues/31) |
| **NVIDIA GeForce RTX 2070** | `0x10DE:0x1F02` | Windows 11 · Driver `610.88` | **6/6 PASS** | `0` | `401 – 1,678 FPS` | Vulkan 1.3 · INT8 Compute | [#34](https://github.com/jdominick05/nyxia/issues/34) |
| **Mesa `llvmpipe` (CPU)** | Software | Ubuntu 24.04 CI | **6/6 PASS** | `0` | CI golden-gated | Software fallback | `linux-lavapipe` CI |

> [!NOTE]
> Across AMD RDNA 3 ([#31](https://github.com/jdominick05/nyxia/issues/31)) and NVIDIA Turing ([#34](https://github.com/jdominick05/nyxia/issues/34)), 4 of 6 GFX10.3 pages (`compute`, `raster3d`, `textures`, `io`) produced **bit-for-bit identical BLAKE3 readback hashes**, with `temporal` and `bvh-rt` showing only expected cross-vendor FP32 rounding differences.

---

## Reporting Compatibility Findings

- **GUI (2 clicks):** Launch **Nyxia Capability Bench** inside `nyxia-app`, click **Run All 6 & Copy Hardware Report**, then click **Open Hardware Issue** (or open the [Hardware Compatibility Report template](https://github.com/jdominick05/nyxia/issues/new?template=hardware_report.yml)).
- **Headless CLI:** Run `VK_LOADER_LAYERS_DISABLE=~implicit~ nyxia-app --bench --page all --frames 1 --validation --json-report report.json`.
- **AI Coding Agent (1-paste automated workflow):** Paste the prompt below into Claude Code, Codex, Antigravity, Cursor, or Gemini CLI to automatically download, SLSA-verify, benchmark your GPU, verify privacy, and submit the issue:

```text
Test my GPU/hardware with Nyxia (https://github.com/jdominick05/nyxia) and file a clean hardware compatibility report issue:

1. Fetch & verify latest portable release:
   - Query `https://api.github.com/repos/jdominick05/nyxia/releases` (include pre-releases, skip drafts) and grab the latest release tag.
   - Download the portable archive matching my OS/arch (`windows-x86_64.zip` or `linux-x86_64.tar.gz`) plus `SHA256SUMS.txt` into a fresh temporary directory.
   - Verify the archive's SHA-256 checksum matches `SHA256SUMS.txt` before extracting. If `gh` is installed and authenticated, also verify SLSA Build Level 3 provenance with `gh attestation verify <archive> --repo jdominick05/nyxia`. Stop if verification fails.

2. Run the headless 6-page Vulkan 1.3 capability bench:
   - Extract the archive into the temp directory and run with `VK_LOADER_LAYERS_DISABLE=~implicit~` (so overlays like Steam/RTSS/OBS/Overwolf don't interfere):
     `nyxia-app --bench --page all --frames 1 --validation --json-report report.json`
   - If `--validation` fails only because `VK_LAYER_KHRONOS_validation` isn't installed on this machine, rerun without `--validation` and note that in Driver & Environment Notes.
   - If `--device 0` is an integrated GPU and a discrete GPU is also present, test the discrete GPU too (try `--device 1`) or report both.

3. Format a privacy-safe report & file the GitHub issue:
   - Read `report.json` and format it using Nyxia's Hardware Compatibility Report Markdown format:
     - Overall (`PASS`/`FAIL`), Nyxia Version (from JSON or release tag), OS / Arch, GPU Adapter (`vendor:device`), Vulkan API / Driver (plus actual driver string like NVIDIA/Adrenalin/Mesa if available), Features line, and the 6-page Markdown table (`Page | Status | Size | Frames | Avg ms | Uncapped FPS | Val Err | Readback BLAKE3` with 12-char hash prefixes).
   - Double-check the final issue body contains zero usernames, hostnames, local file paths, or private data.
   - Open an issue on `jdominick05/nyxia` titled `[hw-report] <GPU Adapter> (<OS>)` via `gh issue create -R jdominick05/nyxia --title "..." --body-file -` (include the report, OS, driver version, any errors/notes, and the checked clean-room privacy box).
   - If `gh` isn't installed or logged in, print the ready-to-paste Markdown report and give me this link to paste it into: https://github.com/jdominick05/nyxia/issues/new?template=hardware_report.yml

4. Clean up: Delete the temporary download/extract directory when finished and give me the link to the filed issue (plus a 2-line summary of my PASS/FAIL & FPS results).
```

### Clean-Room Rule
- Only test and report **clean-room homebrew** or **legally dumped user-owned** software.
- Never attach or name commercial game dumps, keys, firmware, or shader captures (see [SECURITY.md](../SECURITY.md) and [docs/faq.md](faq.md)).
