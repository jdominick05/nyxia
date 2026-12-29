# Nyxia Roadmap

Nyxia follows a phased, clean-room bringup: prove storage, OS isolation, and Vulkan 1.3 shader execution first, then layer the portable `egui` shell, console HLE, D3D12.X graphics bridge, and live commercial title execution on top.

> [!NOTE]
> Nyxia has shipped **[`v0.1.0-alpha.7`](https://github.com/jdominick05/nyxia/releases/tag/v0.1.0-alpha.7)** (plus follow-up `main` improvements), achieving **commercial Xbox Series X|S title boot with full 2D rendering parity** (offline sign-in prompt, 4K video playback, interactive setup/menu UI, live input, persistent `.spvcache` v3 + `VkPipelineCache`, and full offline GDK provider suite). **3D rendering and world initialization** are the active **`v0.1.0-alpha.8`** milestone.

---

## Release Milestones

| Release | Status | Key Deliverables |
|---|---|---|
| **`v0.1.0-alpha.1` – `alpha.5`** | ✅ Shipped | `.szvd` v1 storage & `nyxia-pack`, cross-platform `nyxia-os`, portable `egui` desktop shell, PE32+ loader & Win32/UCRT/API-Set/Winsock2/WinHTTP/MF/Audio DSP HLE, D3D12 COM & DXGI bridge, DXBC SM5, DXIL SM 6.0+/6.6 (`ResourceDescriptorHeap[]`), `NYXS` GFX10.3 → `gfx10-spv`, 10-page `nyxia-bench.szvd`, GPU-compute upscaling bench passes, delay-load & `.pdata` unwinding, `--audit-imports` & `--dry-run-boot`. |
| **[`v0.1.0-alpha.6`](https://github.com/jdominick05/nyxia/releases/tag/v0.1.0-alpha.6)** | ✅ Shipped | Runtime foundation & initial visual output: Xbox Enhanced Barriers (slot 146), bottom-of-pipe writes/waits, dual depth-stencil UAV splitting, `xg_xs` alignment, `UmaAutoImporter` slabs, `RECTLIST`/`QUADLIST`, inline `SQ_IMG_SAMP` static sampler lowering, opt-in RenderDoc hook, `NativeSwapchainPresenter` zero-readback Vulkan swapchain, chrome-free pop-out game window, `Shift+Tab` overlay, `F3` perf HUD, startup pipeline progress screen, and brand icons. |
| **[`v0.1.0-alpha.7`](https://github.com/jdominick05/nyxia/releases/tag/v0.1.0-alpha.7)** *(+ `main`)* | ✅ Shipped | Complete 2D rendering parity & interactive UI on an unmodified retail title: `--launch` CLI, persistent `.spvcache` v3 + `VkPipelineCache` (30 s checkpoints & Settings UI), configurable `Nyxia User` offline profile, live `IGameInput` & configurable keyboard-to-gamepad mapping, `XMem` physical-page backing/aliasing + `ID3D12CommandQueue::UpdatePageMappingsX` (slot 31), `DirectStorage` physical-page transfers, `xg_xs` packed-tail-first tiling, non-XOR GFX10/RDNA2 swizzle detiling (`SW_256B`/`SW_4KB`/`SW_64KB`, 2D thin + 3D thick), 16-byte CBV stride, VS `ISGN`/`ISG1` semantic matching, `CopyMemoryToMemoryX` (slot 62), pooled dynamic staging uploads, `384 MiB` default `.szvd` chunk cache, full offline GDK provider suite (`XUser`, `XAsync`, composite `XTaskQueue`, `XGameSave`, `XPersistentLocalStorage`, `XPackage`, `XStore`, `XDisplay`, `XSpeechSynthesizer`), sandboxed writable console drives, headless `XApu` completion queue, and modular crate submodule refactoring. |
| **`v0.1.0-alpha.8`** | 🔜 Active / Next | **3D rendering & world initialization:** resolve remaining 3D shader/instruction coverage, BCPack texture decompression & swizzle-on-decompression in `DirectStorage`, XOR texture swizzle modes where needed, depth/stencil and pipeline edge cases, and reach stable in-world 3D frames. |
| **`v0.1.0-alpha.9`** | 🔜 Planned | **Gameplay stability & performance:** frame pacing and CPU/GPU upload throughput optimization, memory/descriptor lifetime hardening, audio DSP progression beyond silent-sink mode, and host-side FidelityFX SDK 2.x live-title dispatch wiring. |
| **`v0.1.0-beta.1`** | 🔜 Planned | **Broader title & hardware compatibility:** multi-title bringup across additional commercial titles, expanded Linux RADV/NVIDIA/Intel verification, and broader platform readiness. |

---

## Detailed Bringup Milestones

| Milestone | Status | Key Deliverables |
|---|---|---|
| **1–6. Foundation, Shell, HLE, D3D12, DXIL SM 6.6 & `alpha.5` Bench** | ✅ Complete | `.szvd` v1, `nyxia-os`, `egui` shell, PE32+ loader, Win32/UCRT/GDK/DirectStorage/XAudio2, D3D12/DXGI, DXBC SM5, DXIL SM 6.0+/6.6, `NYXS` GFX10.3, 10-page `nyxia-bench.szvd`, `--audit-imports`, `--dry-run-boot`, and `--scan-dxil`. |
| **7. Retail Executable Loading & Initialization** | ✅ Complete | Unmodified retail PE32+ loading, recursive DLL init, VEH/SEH dispatch, static/dynamic TLS, and offline startup. |
| **8. Xbox Kernel & D3D12X Bring-Up** | ✅ Complete *(core)* | `XMem` physical-page backing/aliasing, `xg_xs` tiling, `UpdatePageMappingsX`, Enhanced Barriers, `CopyMemoryToMemoryX`, and full offline GDK `QueryApiImpl` provider suite. |
| **9. First Retail GPU Submission & Visible Frame** | ✅ Complete | `NOBC`/`XBCH` v3/`FSSM` shader pipeline, UMA slab auto-import, GFX10/RDNA2 swizzle detiling, and `NativeSwapchainPresenter` live output. |
| **10. Main Menu, Video Playback & Interactive Input** | ✅ Complete | Full 2D rendering parity, sign-in prompt, 4K video playback, setup/menu UI, live `IGameInput` + keyboard-to-gamepad input, and warm-boot `.spvcache` v3 / `VkPipelineCache`. |
| **11. 3D World Initialization & Rendering (`alpha.8`)** | 🔜 In Progress | In-world 3D frames, remaining retail shaders, BCPack texture decompression, and XOR swizzle coverage. |
| **12. Gameplay Correctness, Audio & Stability (`alpha.9`)** | 🔜 Planned | Sustained gameplay, audio/DSP decoding beyond silent-sink, and host-side FidelityFX SDK 2.x upscaler dispatch. |
| **13. Performance Optimization (`alpha.9`)** | 🔜 Planned | Reduced upload/staging overhead, shader compilation throughput, and frame-time consistency. |
| **14. Multi-Title & Cross-Platform Compatibility (`beta.1`)** | 🔜 Planned | Additional commercial titles, Linux RADV re-verification, and broader hardware matrix coverage. |

---

## Platform Rollout Plan

Nyxia targets **Windows x86-64** as the initial shipping host while enforcing strict OS and GPU trait boundaries from day one so additional platforms come online cleanly:

| Stage | Platform | Execution & Graphics Path | Status |
|---|---|---|---|
| **C.1** | **Windows x86-64** | Native x86-64 · Win32 `HostMemory` / physical sections / `PageWatch` / `HostClock` / `HostThread` / sync / `RingBufferAudio` / `VirtualInput` · Gantry `VkHost` (Vulkan 1.3) | ✅ Primary shipping target (verified in CI) |
| **C.2** | **Windows ARM64EC** *(e.g. Snapdragon X Elite)* | Native ARM64EC Rust HLE + Gantry · Windows Prism guest translation · Vulkan 1.3 | 🔜 Planned |
| **C.3** | **Linux x86-64 & Steam Deck / SteamOS** | Native x86-64 · `mmap` `HostMemory`, `userfaultfd` WP-async + `PAGEMAP_SCAN` `PageWatch` (Linux kernel `>= 6.7`, falls back to hashing on older/restricted kernels), `HostClock`, `HostThread`, sync, `RingBufferAudio`, `VirtualInput` verified · Vulkan 1.3 (`llvmpipe` in CI; RADV Tier-1 target) | ✅ Foundation verified in CI (Ubuntu 24.04 + `llvmpipe`) |
| **C.4** | **Apple Silicon (macOS & Asahi Linux)** | Rosetta 2 / FEX-Emu · MoltenVK / Honeykrisp initially, optional future `MetalHost` | 🔜 Planned |
| **C.5** | **Android / iOS (Mobile)** | FEX-Emu / host translation · Vulkan 1.3 (Turnip / vendor) or Metal | 🔜 Planned |

---

## Related Docs

- [README.md](../README.md) — Player overview, Quick Start, and controls
- [docs/compatibility.md](compatibility.md) — Current compatibility tiers, subsystem gaps, and GPU matrix
- [docs/architecture.md](architecture.md) — Hybrid Path C stack and modular workspace crate layout
- [docs/upscaling.md](upscaling.md) — Temporal upscaling and FidelityFX 2.x integration status
- [docs/szvd-format.md](szvd-format.md) — `.szvd` v1 container specification, `nyxia-pack` examples, and chunk cache tuning
- [docs/faq.md](faq.md) — Player FAQ and legal/clean-room policy
- [SECURITY.md](../SECURITY.md) — SLSA Level 3 release verification and security policy
