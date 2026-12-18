# Nyxia Roadmap

Nyxia follows a phased, clean-room bringup: prove storage, OS isolation, and Vulkan 1.3 shader execution first, then layer the portable `egui` shell, console HLE, and D3D12 graphics bridge on top.

> [!NOTE]
> Nyxia has reached **Milestone 6G+ (API-Set/UCRT/Win32/GameCore/Winsock2/WinHTTP/MF/Audio DSP HLE, DXIL SM 6.0+/6.6 `ResourceDescriptorHeap[]`, GPU-Compute Vulkan 1.3 FSR 4/FG, and Recursive Import Audit / `LaunchPlan`)**. Clean-room Win64 PE32+ + D3D12 + GFX10.3/DXIL homebrew executables and the 10-page living `nyxia-bench.szvd` showcase boot live on Gantry `VkHost`; retail console titles remain unsupported while broader console kernel/shader coverage is expanded.

---

## Feature & Architecture Milestones

| Milestone | Status | Key Deliverables |
|---|---|---|
| **1. Foundation & Storage** | ✅ Complete | `.szvd` v1 seekable Zstd container & `LayeredVfs` (`nyxia-vfs`), `nyxia-pack` CLI, cross-platform `nyxia-os` traits (Windows + Linux), `nyxia-app --smoke` proving GFX10.3 → SPIR-V 1.6 → Vulkan 1.3 via [Gantry](https://github.com/jdominick05/gantry), CI & privacy gates. |
| **2. Portable Shell & Library (`egui`)** | ✅ Complete | Portable `egui`/`eframe` desktop UI (`nyxia-config.json` beside executable), `.szvd` library scanner & metadata inspector, live pack/delta/verify GUI, Gantry GPU probe/self-test, theme system, and deterministic headless visual PNG regression suite in CI. |
| **3. Console Kernel / OS HLE (`nyxia-hle`)** | ✅ Complete (3A–3B) | Clean-room PE32+ (AMD64) loader, dynamic DLL import/export resolution, TLS, guest threading/sync/heap, VFS file I/O, and `XInputGetState` over `nyxia-os` and `TitleVfs`. |
| **4A. D3D12 Bridge (`nyxia-d3d12`)** | ✅ Complete | Clean-room Win64 `extern "win64"` COM vtable bridge (`ID3D12Device`, `ID3D12CommandQueue`, `ID3D12GraphicsCommandList`, `ID3D12Resource`, `ID3D12Fence`, `ID3D12RootSignature`, `ID3D12PipelineState`), `NYXS` GFX10.3 → SPIR-V 1.6 shader cache, and `VkHost` E2E tests. |
| **4B. DXGI Presentation & Live Homebrew Viewport** | ✅ Complete | Cross-platform `IDXGIFactory4` / `IDXGISwapChain3` + `FrameSink`, `nyxia-hle` + `nyxia-d3d12` runtime integration, interactive **Launch** emulation viewport with keyboard→`XInput` forwarding & PE32+ import diagnostics, built-in clean-room D3D12 homebrew demo (`--homebrew-demo`), and real Vulkan rendered-frame CI golden gate. |
| **4C. `DirectX-Graphics-Samples` DXBC CBV/Texture & `Win32Application`** | ✅ Complete | Pure-Rust DXBC SM5 CBV/SRV/static sampler translation, `GetCopyableFootprints`, `D3D12_APPEND_ALIGNED_ELEMENT`, and `Win32Application` message loop in `user32.dll`, plus one-click SHA-256-verified in-place updater and no-blank-console Windows GUI subsystem. |
| **5A. Clean-Room DXIL SM 6.0+ → SPIR-V 1.6** | ✅ Complete | Pure-Rust LLVM 3.7 bitcode DXIL parser and SPIR-V 1.6 emitter (`dxil-sm6` live in `nyxia-bench.szvd`) supporting `cs_6_0`/`vs_6_0`/`ps_6_0` and `DxilResource`/RootSignature binding. |
| **5B. FidelityFX SDK 2.x FFI + FSR 3.1.5 Frame Gen + FSR 4 INT8/FP8** | ✅ Complete | Dynamic FidelityFX SDK 2.x FFI seam, motion-compensated `t = 0.5` optical-flow `FrameGenSynthesizer`, and `Fsr4TemporalUpscaler` (`Fp8Rdna4` / `Int8Compute` Lanczos-2 + RCAS), showcased live on Page 8 (`fsr4-fg`) of `nyxia-bench.szvd`. |
| **5C. Xbox GDK / `XAudio2` / `DirectStorage` HLE** | ✅ Complete | `xgameruntime.dll` (`XGameRuntimeInitialize`, `XTaskQueue`, `XAsync`, `XUser`, `XSystem`), `dstorage.dll` (`DStorageGetFactory`, async file readback from `.szvd`), and `xaudio2_9.dll` (`XAudio2Create`, mastering/source voices over `RingBufferAudio`), showcased live on Page 9 (`xbox-gdk`) of `nyxia-bench.szvd`. |
| **6A. GPU-Compute Upscaling & 100-Frame Bench Timing** | ✅ Complete | Vulkan 1.3 compute-accelerated `gpu_upscale.rs` for temporal upscaling, FSR 4 Lanczos-2 + RCAS, and FSR 3.1.5 Frame Gen (15×–36× speedup), plus 10-warmup + 100-frame median/P95 timing in `nyxia-bench.szvd`. |
| **6B–6E. Expanded Win32, API-Set, Winsock2, WinHTTP, MF & Audio DSP HLE** | ✅ Complete | API-Set schema resolution, UCRT/Win32/GameCore exports, `ws2_32.dll`, `winhttp.dll`, Media Foundation stubs, and Audio DSP HLE inside `nyxia-hle`. |
| **6F. DXIL SM 6.0+/6.6 Structured CFG, Textures, Samplers & Bindless Heap** | ✅ Complete | Structured CFG/loops/phi nodes, texture/sampler/`RWTexture` bindings, and SM 6.6 `ResourceDescriptorHeap[]` bindless compute showcased live on Page 10 (`dxil-sm66`) of `nyxia-bench.szvd`. |
| **6G. Delay-Load, `.pdata` Unwinding, Recursive Audit & `LaunchPlan`** | ✅ Complete | Delay-load import resolution, `.pdata` exception unwinding, recursive `.szvd` import auditing, and dry-run `LaunchPlan` diagnostics. |
| **6H. CLI Audit / Dry-Run Boot Wiring & `alpha.4` Release Prep** | 🔜 In Progress | `--audit-imports` and `--dry-run-boot` CLI wiring in `nyxia-app`, 10-page `nyxia-bench.szvd` v3, and documentation sync. |
| **7. Retail Executable Loading & Initialization** | 🔜 In Progress | Retail executable loading and initialization. |
| **8. Xbox Kernel & D3D12X Bring-Up** | 🔜 In Progress | Xbox kernel and D3D12X bring-up. |
| **9. Platform Portability** | 🔜 Planned | Platform portability. |
| **10. First Retail GPU Submission** | 🔜 Planned | First retail GPU submission. |
| **11. First Visible Retail Frame** | 🔜 Planned | First visible retail frame. |
| **12. Main Menu & Interactive Input** | 🔜 Planned | Main menu and interactive input. |
| **13. In-Game Rendering** | 🔜 Planned | In-game rendering. |
| **14. Rendering Correctness & Stability** | 🔜 Planned | Rendering correctness and stability. |
| **15. Performance Optimization** | 🔜 Planned | Performance optimization. |
| **16. Multi-Title Compatibility** | 🔜 Planned | Multi-title compatibility. |

---

## Platform Rollout Plan

Nyxia targets **Windows x86-64** as the initial shipping host while enforcing strict OS and GPU trait boundaries from day one so additional platforms come online cleanly:

| Stage | Platform | Execution & Graphics Path | Status |
|---|---|---|---|
| **C.1** | **Windows x86-64** | Native x86-64 · Win32 `HostMemory` / `PageWatch` / `HostClock` / `HostThread` / sync / `RingBufferAudio` / `VirtualInput` · Gantry `VkHost` (Vulkan 1.3) | ✅ Primary bringup target (verified in CI) |
| **C.2** | **Windows ARM64EC** *(e.g. Snapdragon X Elite)* | Native ARM64EC Rust HLE + Gantry · Windows Prism guest translation · Vulkan 1.3 | 🔜 Planned |
| **C.3** | **Linux x86-64 & Steam Deck / SteamOS** | Native x86-64 · `mmap` `HostMemory`, `HostClock`, `HostThread`, sync, `RingBufferAudio`, `VirtualInput` verified (`userfaultfd` `PageWatch` stubbed) · Vulkan 1.3 (`llvmpipe` in CI; RADV Tier-1 target) | ✅ Foundation verified in CI (Ubuntu 24.04 + `llvmpipe`) |
| **C.4** | **Apple Silicon (macOS & Asahi Linux)** | Rosetta 2 / FEX-Emu · MoltenVK / Honeykrisp initially, optional future `MetalHost` | 🔜 Planned |
| **C.5** | **Android / iOS (Mobile)** | FEX-Emu / host translation · Vulkan 1.3 (Turnip / vendor) or Metal | 🔜 Planned |

---

## Related Docs

- [README.md](../README.md) — Project overview, SLSA verification, and `nyxia-pack` quickstart
- [docs/compatibility.md](compatibility.md) — Current compatibility tiers and tested targets
- [docs/architecture.md](architecture.md) — Hybrid Path C stack and workspace crate boundaries
- [docs/upscaling.md](upscaling.md) — Temporal upscaling and FidelityFX 2.x integration
- [docs/szvd-format.md](szvd-format.md) — `.szvd` v1 container specification
- [docs/faq.md](faq.md) — Player FAQ and legal/clean-room policy
