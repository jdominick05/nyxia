# Nyxia Architecture

Nyxia is a clean-room `AGPL-3.0-or-later` Xbox Series X|S (Gen9) emulator workspace built in Rust on top of the MIT-licensed [Gantry](https://github.com/jdominick05/gantry) GPU core (`rev = "067f3d9"`, including the Linux Mesa RADV canonical 48-bit VA fix).

See [README.md](../README.md) for the player-facing overview, [docs/compatibility.md](compatibility.md) for compatibility status, and [docs/roadmap.md](roadmap.md) for upcoming milestones.

---

## Hybrid Path C Emulator Stack

Nyxia owns what determines compatibility, storage efficiency, portability, and legal cleanliness—while leveraging host CPU translation where available instead of spending years writing a bespoke x86-64-to-ARM64 JIT from scratch:

```mermaid
flowchart TD
    Title["User-Owned Decrypted Title (Loose Dir / Raw Image / .szvd Container)"] --> VFS["Unified TitleVfs Trait (nyxia-vfs)"]
    VFS --> HLE["Clean-Room Console / Win64 HLE (nyxia-hle) over nyxia-os"]
    HLE --> CPU["CPU Execution Layer (x86-64 Native / Prism / Rosetta 2 / FEX-Emu)"]
    HLE --> D3D["D3D12 & DXGI Bridge (nyxia-d3d12)"]
    D3D --> GPU["Gantry GPU Core (Pinned MIT: gfx10-spv + gantry-host-api)"]
    GPU --> VK["VkHost (gantry-host, Vulkan 1.3 · llvmpipe CI / AMD RDNA / NVIDIA / Intel)"]
    D3D --> SINK["Cross-Platform FrameSink + FidelityFX 2.x Upscaler Seam"]
    GPU -. "Future" .-> MTL["Future MetalHost (Apple Silicon Metal 3)"]
```

---

## Current Workspace Crate Boundaries

The implemented foundation enforces strict module and license boundaries from day one:

```mermaid
flowchart TD
    APP["nyxia-app (Portable egui GUI, Launch Viewport, Upscaler Seam, CLI Demos)"]
    PACK["nyxia-pack (CLI: pack / delta / verify / info / extract)"]
    HLE["nyxia-hle (PE32+ Loader, Win64/CRT/user32 HLE, Xbox GDK, DirectStorage, XAudio2)"]
    D3D["nyxia-d3d12 (Win64 COM D3D12, DXGI FrameSink, DXBC/DXIL/NYXS Shaders)"]
    VFS["nyxia-vfs (TitleVfs, .szvd v1, LooseDirVfs, LayeredVfs)"]
    OS["nyxia-os (HostMemory, PageWatch, HostClock, HostThread, Sync, Audio, Input)"]
    SPV["gfx10-spv (MIT: GFX10.3 to SPIR-V 1.6)"]
    API["gantry-host-api (MIT: HostGpu Trait)"]
    VK["gantry-host (MIT: Vulkan 1.3 VkHost)"]

    APP --> VFS
    APP --> OS
    APP --> HLE
    APP --> D3D
    APP --> SPV
    APP --> API
    APP --> VK
    PACK --> VFS
    HLE --> VFS
    HLE --> OS
    D3D --> SPV
    D3D --> API
    VK --> API
    VK --> SPV
```

### Workspace Crates

| Crate / Module | Status | Responsibility |
|---|---|---|
| `crates/nyxia-vfs` | Implemented | `TitleVfs` trait (`read_at` via lock-free positional OS I/O), `.szvd` v1 streaming multi-threaded reader/writer, `LooseDirVfs`, `LayeredVfs` with delta overlays and whiteouts, BLAKE3 Merkle integrity, and raw image adapter traits (`RawImageAdapter`, `XvdAdapter`). |
| `crates/nyxia-pack` | Implemented | Standalone CLI tool for creating, patching (`delta`), verifying, inspecting (`info`), and extracting `.szvd` v1 virtual disk containers. |
| `crates/nyxia-os` | Implemented | Cross-platform neutral OS trait seam: `HostMemory`, `PageWatch`, `HostClock`, `HostThread` (`StdHostThread`), sync primitives (`HostEvent`, `HostSemaphore`, `HostMutex`, `AddressWaitTable`), `RingBufferAudio`, and `VirtualInput` (Linux `PageWatch` currently stubbed). |
| `crates/nyxia-hle` | Implemented | Clean-room PE32+ (AMD64) loader, recursive `.szvd` DLL loading, delay-load & `.pdata` unwinding, API-Set/UCRT/Win32/GameCore/Winsock2/WinHTTP/MF/Audio DSP HLE, export forwarders, `DllMain` & PE static/dynamic TLS, Win64 threads/sync/heap/XInput, Xbox GDK (`xgameruntime`), `DirectStorage` over `.szvd`, `XAudio2` over `RingBufferAudio`, recursive import audit, and `LaunchPlan`. |
| `crates/nyxia-d3d12` | Implemented | Clean-room Win64 `extern "win64"` COM D3D12 + DXGI swapchain (`FrameSink`), Gantry RFC 0021 placed resources (`CreateHeap`/`CreatePlacedResource`), `D3D12SerializeRootSignature`, pure-Rust DXBC SM5 → SPIR-V 1.6, clean-room DXIL SM 6.0+/6.6 (structured CFG, loops, phi, textures, samplers, `ResourceDescriptorHeap[]`) → SPIR-V 1.6, and `NYXS` GFX10.3 → `gfx10-spv` BLAKE3 shader cache. |
| `crates/nyxia-app` | Implemented | Portable `egui`/`eframe` desktop shell (8 Dark/Light themes, List/Grid cover art, `.szvd` browser & packer, no-blank-console Windows GUI, one-click SHA-256-verified in-place updater), live Launch emulation viewport (`Uncapped`/`60`/`120` pacing), 10-page living `nyxia-bench.szvd` v3 showcase, GPU-compute Vulkan 1.3 `gpu_upscale.rs` FSR 4/FG + FidelityFX SDK 2.x FFI, deterministic `--dump-ui-png`, and `--smoke` / `--homebrew-demo` / `--homebrew-3d-demo` / `--bench` / `--audit-imports` / `--dry-run-boot` runners. |

---

## Graphics, Presentation & Upscaling Bridges

- **Gantry RFC 0021 Placed Resources:** `nyxia-d3d12` implements `ID3D12Device::CreateHeap` and `CreatePlacedResource` on top of `gantry-host-api`, enabling explicit heap-backed resource aliasing without per-resource driver allocations.
- **Shader Bridge (DXBC SM5, DXIL SM 6.0+ & `NYXS` GFX10.3):** `nyxia-d3d12` supports clean-room `NYXS` GFX10.3 shader packages (compiled via `gfx10-spv` and cached by BLAKE3 digest), pure-Rust DXBC SM5 → SPIR-V 1.6 translation, and clean-room DXIL SM 6.0+ (LLVM 3.7 bitcode) → SPIR-V 1.6 compilation alongside `D3D12SerializeRootSignature`.
- **Cross-Platform `FrameSink` & Temporal Upscaling:** `IDXGISwapChain3` presents rendered frames into a neutral `FrameSink` consumed by `nyxia-app`'s live Launch viewport and FidelityFX SDK 2.x FFI / temporal upscaler seam (`BuiltInTemporal`, `Fsr315`, `FrameGenSynthesizer`, `Fsr4` INT8/FP8). See [docs/upscaling.md](upscaling.md) for details.

---

## Strict Dependency & Clean-Room Rules

- **Versioned MIT Gantry boundary:** `nyxia-d3d12` and `nyxia-app` depend only on pinned MIT Gantry crates (`gfx10-spv`, `gantry-host-api`, `gantry-host` at `rev = "067f3d9"` in `Cargo.toml`). Emulator-specific logic never leaks back into Gantry.
- **OS trait isolation:** `nyxia-os` exposes pure Rust traits and typed errors so Windows, Linux, and future platforms share identical upper-layer contracts.
- **Clean-room provenance:** All crates and specifications (including [docs/szvd-format.md](szvd-format.md)) are original clean-room implementations; third-party dependencies are tracked in [THIRD_PARTY.md](../THIRD_PARTY.md).

---

## Developer Smoke Proof (`nyxia-app --smoke`)

`nyxia-app --smoke` exercises the full Slice 1 pipeline end to end without external assets:

1. Packs a hand-assembled, clean-room GFX10.3 compute shader into a `.szvd` container using `SzvdWriter`.
2. Mounts it through `LayeredVfs` and verifies BLAKE3 integrity.
3. Translates GFX10.3 machine words to SPIR-V 1.6 via `gfx10_spv`.
4. Submits the compute pipeline to `gantry_host::vkhost::VkHost` behind `Box<dyn HostGpu>` and verifies exact output buffer readback with `0` Vulkan validation errors.

```bash
cargo run --release -p nyxia-app -- --smoke --device 0 --validation
```

> **Windows tip:** If third-party implicit Vulkan layers (overlays, capture hooks) interfere with `VK_LAYER_KHRONOS_validation`, run with `VK_LOADER_LAYERS_DISABLE=~implicit~`.
