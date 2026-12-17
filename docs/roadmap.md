# Nyxia Roadmap

Nyxia follows a phased, clean-room bringup: prove storage, OS isolation, and Vulkan 1.3 shader execution first, then layer the portable `egui` shell, console HLE, and D3D12 graphics bridge on top.

> [!NOTE]
> Nyxia has reached **Milestone 4B (Live D3D12 Homebrew Boot)**. Clean-room Win64 PE32+ + D3D12 + GFX10.3 homebrew executables boot live on Gantry `VkHost`; retail console titles remain unsupported while additional console DLLs/APIs are implemented.

---

## Feature & Architecture Milestones

| Milestone | Status | Key Deliverables |
|---|---|---|
| **1. Foundation & Storage** | ✅ Complete | `.szvd` v1 seekable Zstd container & `LayeredVfs` (`nyxia-vfs`), `nyxia-pack` CLI, cross-platform `nyxia-os` traits (Windows + Linux), `nyxia-app --smoke` proving GFX10.3 → SPIR-V 1.6 → Vulkan 1.3 via [Gantry](https://github.com/jdominick05/gantry), CI & privacy gates. |
| **2. Portable Shell & Library (`egui`)** | ✅ Complete | Portable `egui`/`eframe` desktop UI (`nyxia-config.json` beside executable), `.szvd` library scanner & metadata inspector, live pack/delta/verify GUI, Gantry GPU probe/self-test, theme system, and deterministic headless visual PNG regression suite in CI. |
| **3. Console Kernel / OS HLE (`nyxia-hle`)** | ✅ Complete (3A–3B) | Clean-room PE32+ (AMD64) loader, dynamic DLL import/export resolution, TLS, guest threading/sync/heap, VFS file I/O, and `XInputGetState` over `nyxia-os` and `TitleVfs`. |
| **4A. D3D12 Bridge (`nyxia-d3d12`)** | ✅ Complete | Clean-room Win64 `extern "win64"` COM vtable bridge (`ID3D12Device`, `ID3D12CommandQueue`, `ID3D12GraphicsCommandList`, `ID3D12Resource`, `ID3D12Fence`, `ID3D12RootSignature`, `ID3D12PipelineState`), `NYXS` GFX10.3 → SPIR-V 1.6 shader cache, and `VkHost` E2E tests. |
| **4B. DXGI Presentation & Live Homebrew Viewport** | ✅ Complete | Cross-platform `IDXGIFactory4` / `IDXGISwapChain3` + `FrameSink`, `nyxia-hle` + `nyxia-d3d12` runtime integration, interactive **Launch** emulation viewport with keyboard→`XInput` forwarding & PE32+ import diagnostics, built-in clean-room D3D12 homebrew demo (`--homebrew-demo`), and real Vulkan rendered-frame CI golden gate. |
| **4C+. Retail Bringup & Compatibility** | 🔜 In Progress | Expanded Win32/console kernel APIs, shader/PSO coverage, and public compatibility tracker ([docs/compatibility.md](compatibility.md)). |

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
