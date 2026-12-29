# Nyxia Compatibility Status

As of **`v0.1.0-alpha.7+`**, Nyxia boots an **unmodified commercial Xbox Series X|S title on real Vulkan 1.3 hardware with full 2D rendering parity**—progressing through the account sign-in prompt, 4K video playback, interactive setup/menu UI, live controller/keyboard input, and initial level/asset streaming. **3D world initialization and rendering** are the active **`v0.1.0-alpha.8`** milestone.

See [docs/roadmap.md](roadmap.md) for the milestone plan and [docs/upscaling.md](upscaling.md) for temporal upscaling and frame pacing details.

---

## Compatibility Tiers

| Tier | Meaning |
|---|---|
| **Playable** | Runs from start to finish with playable performance, working input, and no major rendering or stability blockers. |
| **In-Game** | Enters gameplay beyond menus, but has significant graphical glitches, missing audio/input, crashes, or low performance. |
| **Menus** | Boots into title screens or menus with interactive input and 2D presentation, but fails or hangs when entering 3D gameplay. |
| **Boots** | Loads executable and initializes graphics/OS subsystems, rendering initial frames or diagnostics without full interaction. |
| **Diagnostics Only** | Runs synthetic self-tests or compute/smoke proofs without interactive title presentation. |
| **Nothing** | Fails to load, crashes during startup, or depends on unimplemented kernel/DXIL/D3D12 features. |

---

## Title & Workload Compatibility Matrix

| Target / Workload | Category | Status | Verified Environments | Notes |
|---|---|---|---|---|
| **Unmodified Retail Title (Gen9)** | Commercial Retail | **Menus** | Windows 11 · Vulkan 1.3 | Boots through offline sign-in prompt, 4K video playback, interactive setup/menu UI, live `IGameInput`/keyboard input, and initial level/asset streaming (`v0.1.0-alpha.7+`). 3D world initialization and remaining shaders are tracked in `v0.1.0-alpha.8`. |
| **Bundled `Nyxia Capability Bench`** (`titles/nyxia-bench.szvd`, `--bench`) | Clean-Room Homebrew | **Playable** | AMD RDNA 3/4 (Windows) · NVIDIA Turing/Ada/Blackwell (Windows) · Mesa `llvmpipe` (Ubuntu 24.04 CI / Linux) | 10-page living capability showcase (`compute`, `raster3d`, `textures`, `temporal`, `io`, `bvh-rt`, `dxil-sm6`, `fsr4-fg`, `xbox-gdk`, `dxil-sm66`) with pop-out window, GPU-compute FSR 4/FG, 100-frame warmed-up median/P95 timing, XInput/audio feedback, and `0` validation errors. |
| **Built-in D3D12 Homebrew Demo** (`nyxia-app --homebrew-demo`) | Clean-Room Homebrew | **Playable** | AMD RDNA3 (Windows) · Mesa `llvmpipe` (Ubuntu 24.04 CI) | Exercises `nyxia-hle` PE32+ + `nyxia-d3d12` (`ID3D12Device`, `IDXGISwapChain3`, `FrameSink`, `XInput`) with `0` Vulkan validation errors. |
| **Built-in 3D Temporal GFX10.3 Demo** (`nyxia-app --homebrew-3d-demo`) | Clean-Room Homebrew | **Playable** | AMD RDNA3 (Windows) · Mesa `llvmpipe` (Ubuntu 24.04 CI) | Rotating 3D geometry with `GFX10.3 -> SPIR-V 1.6`, depth + motion vectors, and temporal upscaling seam (`0` Vulkan validation errors). |
| **Open-Source D3D12 / GDK Bringup (DXBC SM5, DXIL SM 6.0+/6.6, Xbox GDK)** | Open-Source Bringup | **In-Game** | AMD RDNA3 (Windows) · Mesa `llvmpipe` (Ubuntu 24.04 CI) | `DirectX-Graphics-Samples` patterns (`D3D12HelloTriangle`, `D3D12HelloConstBuffers`, `D3D12HelloTexture`), clean-room DXIL SM 6.0+/6.6 (`ResourceDescriptorHeap[]`) → SPIR-V 1.6, and Xbox GDK / `DirectStorage` / `XAudio2` HLE verified end-to-end with `0` Vulkan validation errors. |
| **Gantry GPU Smoke Proof** (`nyxia-app --smoke`) | Diagnostics | **Diagnostics Only** | AMD RDNA3 (Windows) · Mesa `llvmpipe` (Ubuntu 24.04 CI) | Mounts `.szvd` via `LayeredVfs`, verifies BLAKE3 integrity, compiles GFX10.3 compute shader, and verifies exact buffer readback. |
| **Broader Retail Xbox Series X|S Catalog** | Commercial Retail | **Untested / Nothing** | — | Multi-title compatibility is targeted for `v0.1.0-beta.1` after 3D world init (`alpha.8`) and gameplay stability/performance (`alpha.9`). |

---

## Subsystem Implementation Coverage (`v0.1.0-alpha.7+`)

| Subsystem | Implemented Coverage | Known Gaps / Pending |
|---|---|---|
| **Win32, CRT & Loader (`nyxia-hle`)** | PE32+ loader, recursive `.szvd` DLL loading, delay-load imports, `.pdata`/VEH unwinding, static/dynamic TLS, API-Set schema, UCRT, extended Win32, `user32` message loop, WinRT, ETW/crypto stubs, threadpool, sandboxed writable console drives (`settings:`, `t:`, `p:`, `pls:`). | Broader undocumented Win32/WinRT surface coverage for additional titles. |
| **Xbox GDK Providers (`nyxia-hle/src/gdk/`)** | Offline `QueryApiImpl` providers for `XSystem`, `XGame`, `XNetworking` (offline-safe), `XUser` (configurable `Nyxia User` profile), `XUserDevice`, `XAsync`, composite `XTaskQueue`, `XPersistentLocalStorage`, `XGameSave`, `XPackage`, `XStore`, `XDisplay`, and `XSpeechSynthesizer`. | Online/multiplayer services intentionally offline; niche provider slots still return `E_NOTIMPL`. |
| **Memory & Tiling (`nyxia-hle/src/gamecore/`, `nyxia-os`)** | `XMem` physical-page backing and aliasing (`MEM_PHYSICAL` placeholder replacement, 4 KiB PFN stride for 64 KiB pages), `xg_xs` packed-tail-first reverse-mip tiling/address computer, and `ID3D12CommandQueue::UpdatePageMappingsX` (slot 31). | Full edge-case coverage across all console allocation flags and multi-title memory patterns. |
| **DirectStorage (`nyxia-hle/src/dstorage.rs`)** | `IDStorageFactory` / `IDStorageFactoryX2` / `IDStorageQueueX` over `TitleVfs`, RFC 1950 zlib decompression, and deferred physical-page array transfers. | **BCPack hardware texture decompression** and hardware **swizzle-on-decompression** requests are not yet implemented (`bcpack_mode != 0` / `swizzle_mode != 0` return unsupported errors). |
| **Input (`nyxia-hle/src/gamecore/gameinput.rs`, `nyxia-app`)** | Live `IGameInput` device enumeration and reading history, 4-slot Windows XInput polling, and configurable title-neutral keyboard-to-gamepad input mapping. | Force feedback / racing wheel / niche device kinds not yet wired to physical hardware. |
| **Audio (`nyxia-hle`)** | `XAudio2` over `RingBufferAudio` (+ Windows `winmm`), headless WASAPI + Spatial Audio COM HLE, `IAcpHal`, `XDsp`, and headless `XApu` FIFO command/result completion queue. | `XApu`/`IAcpHal`/`XDsp` operate as headless silent-sink DSP backends (no hardware DSP decode/mixing yet). |
| **D3D12.X & Presentation (`nyxia-d3d12`)** | Win64 + Xbox-origin COM bridge, Gantry RFC 0021 placed resources, Enhanced Barriers (slot 146), bottom-of-pipe writes/waits, `CopyMemoryToMemoryX` (slot 62), `RECTLIST`/`QUADLIST`, dual depth-stencil UAV plane splitting, non-XOR GFX10/RDNA2 swizzle detiling (`SW_256B`, `SW_4KB`, `SW_64KB`, 2D thin + 3D thick), 16-byte CBV stride, VS `ISGN`/`ISG1` semantic matching, pooled dynamic staging uploads, adaptive hot/cold UMA scanning, and zero-readback `NativeSwapchainPresenter`. | XOR texture swizzle modes, full 3D rendering feature parity, and remaining Xbox-specific command-list/device slots. |
| **Shaders & Caching (`nyxia-d3d12`)** | Pure-Rust DXBC SM5 → SPIR-V 1.6, clean-room DXIL SM 6.0+/6.6 (`ResourceDescriptorHeap[]`, structured CFG/loops/phi/textures/samplers) → SPIR-V 1.6, `NYXS` GFX10.3 + stripped `NOBC`/`XBCH` v3/`FSSM` → `gfx10-spv` (with inline `SQ_IMG_SAMP` static sampler lowering), `.spvcache` v3 compressed disk cache (30 s checkpoints + negative/budget entries), and `VkPipelineCache` persistence. | Remaining retail 3D shader patterns / unsupported GFX10.3 or DXIL instructions tracked for `v0.1.0-alpha.8`. |
| **Upscaling & Frame Generation (`nyxia-app`)** | Nyxia's own clean-room temporal, Lanczos-2 + RCAS, and `t = 0.5` midpoint compute filters (`GpuUpscalePipelines`) inside `nyxia-bench.szvd` and `--homebrew-3d-demo`; Authenticode-verified FidelityFX SDK 2.4 Vulkan DLL probing in `fidelityfx/` via `nyxia-os` (`ffx_ffi.rs`). | Title sessions do not use the upscaler yet, and external `ffxDispatch` is not wired yet: `FidelityFxUpscaler` always runs Nyxia's own built-in filter even when signed SDK 2.4 DLLs are present (Linux/macOS always use the built-in filter). |

---

## Verified GPU Hardware Matrix (`nyxia-bench.szvd`)

Community and CI hardware reports verifying the evolving `nyxia-bench.szvd` capability suite (earlier 6-page v1 and 9-page v2 reports noted; 10-page v3 reports active):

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
> **Tracked Linux Mesa RADV Phoenix (`0x1002:0x15BF`) follow-up:** Alongside the passing Linux Mesa `26.2.8` `llvmpipe` 6/6 software fallback report in [#43](https://github.com/jdominick05/nyxia/issues/43) (`Validation: inactive (N/A)`), Linux Mesa RADV Phoenix (`0x1002:0x15BF`) exposed a Gantry >48-bit buffer device address issue. The canonical 48-bit VA fix landed in Gantry (`jdominick05/gantry#11`) and is included in the current pinned revision (`569e7fc`), awaiting Linux RADV re-verification.
>
> **Cross-generation & cross-vendor determinism:** All 6 v1 pages produced **bit-for-bit identical BLAKE3 hashes** between AMD RDNA 3 ([#31](https://github.com/jdominick05/nyxia/issues/31)) and AMD RDNA 4 ([#38](https://github.com/jdominick05/nyxia/issues/38)), and **all 6 pages matched bit-for-bit** between NVIDIA Turing ([#34](https://github.com/jdominick05/nyxia/issues/34)) and NVIDIA Blackwell ([#37](https://github.com/jdominick05/nyxia/issues/37)). Across AMD and NVIDIA, 4 of 6 v1 pages (`compute`, `raster3d`, `textures`, `io`) match bit-for-bit, with `temporal` and `bvh-rt` differing only by expected FP32 rounding.

---

## Reporting Compatibility Findings

- **GUI (2 clicks):** Launch **Nyxia Capability Bench** inside `nyxia-app`, click **Run All 10 & Copy Report**, then click **Open Hardware Issue** (or open the [Hardware Compatibility Report template](https://github.com/jdominick05/nyxia/issues/new?template=hardware_report.yml)).
- **Headless CLI:** Run `VK_LOADER_LAYERS_DISABLE=~implicit~ nyxia-app --bench --page all --frames 100 --validation --json-report report.json`.
- **AI Coding Agent (source-first, audit-friendly workflow):** Paste the prompt below into Claude Code, Codex, Antigravity, Cursor, or Gemini CLI. Inspecting and building from source avoids untrusted-binary safety refusals while still producing a verified hardware report:

```text
I want to submit a Vulkan 1.3 GPU hardware compatibility report for the open-source Rust project Nyxia (https://github.com/jdominick05/nyxia).

1. Inspect & run the benchmark (source-first):
   - Clone `https://github.com/jdominick05/nyxia` into a fresh temporary directory and briefly inspect `crates/nyxia-app/src/main.rs` and `crates/nyxia-app/src/bench/mod.rs` to verify it is a benign local Vulkan 1.3 benchmark.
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
