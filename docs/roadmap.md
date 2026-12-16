# Nyxia Roadmap

Nyxia follows a phased, clean-room bringup: prove storage, OS isolation, and Vulkan 1.3 shader execution first, then layer the portable `egui` shell, console HLE, and D3D12 graphics bridge on top.

> [!NOTE]
> Nyxia is currently in **Milestone 1 (Foundation)**. Retail games do not boot yet.

---

## Feature & Architecture Milestones

| Milestone | Status | Key Deliverables |
|---|---|---|
| **1. Foundation & Storage** | ✅ Complete | `.szvd` v1 seekable Zstd container & `LayeredVfs` (`nyxia-vfs`), `nyxia-pack` CLI, cross-platform `nyxia-os` traits (Windows + Linux), `nyxia-app --smoke` proving GFX10.3 → SPIR-V 1.6 → Vulkan 1.3 via [Gantry](https://github.com/jdominick05/gantry), CI & privacy gates. |
| **2. Portable Shell & Library (`egui`)** | ✅ Core Complete | Portable `egui`/`eframe` desktop UI (`nyxia-config.json` beside executable), `.szvd` library scanner & metadata inspector, live pack/delta/verify GUI, Gantry GPU probe/self-test, and deterministic headless visual PNG regression suite in CI *(controller mapping & shader cache UI follow with HLE/D3D12)*. |
| **3. Console Kernel / OS HLE (`nyxia-hle`)** | 🔜 Planned | Clean-room console kernel & Win64 HLE built over `nyxia-os` (`HostMemory`, `PageWatch`, `HostThread`, `HostClock`, `HostAudio`, `HostInput`) and `TitleVfs`. |
| **4. D3D12 Bridge & First Game Boot (`nyxia-d3d12`)** | 🔜 Planned | Console D3D12 command & shader-container bridge onto `gfx10-spv` and `HostGpu`, homebrew & first bootable title targets, public compatibility tracker (`docs/compatibility.md`). |

---

## Platform Rollout Plan

Nyxia targets **Windows x86-64** as the initial shipping host while enforcing strict OS and GPU trait boundaries from day one so additional platforms come online cleanly:

| Stage | Platform | Execution & Graphics Path | Status |
|---|---|---|---|
| **C.1** | **Windows x86-64** | Native x86-64 · Win32 `HostMemory` / `PageWatch` / `HostClock` (`HostThread` / `HostAudio` / `HostInput` planned) · Gantry `VkHost` (Vulkan 1.3) | ✅ Primary bringup target (verified in CI) |
| **C.2** | **Windows ARM64EC** *(e.g. Snapdragon X Elite)* | Native ARM64EC Rust HLE + Gantry · Windows Prism guest translation · Vulkan 1.3 | 🔜 Planned |
| **C.3** | **Linux x86-64 & Steam Deck / SteamOS** | Native x86-64 · `mmap` `HostMemory` & `HostClock` verified (`userfaultfd` `PageWatch`, `futex`, PipeWire planned) · Vulkan 1.3 (`llvmpipe` in CI; RADV Tier-1 target) | ✅ Foundation verified in CI (Ubuntu 24.04 + `llvmpipe`) |
| **C.4** | **Apple Silicon (macOS & Asahi Linux)** | Rosetta 2 / FEX-Emu · MoltenVK / Honeykrisp initially, optional future `MetalHost` | 🔜 Planned |
| **C.5** | **Android / iOS (Mobile)** | FEX-Emu / host translation · Vulkan 1.3 (Turnip / vendor) or Metal | 🔜 Planned |

---

## Related Docs

- [README.md](../README.md) — Project overview and `nyxia-pack` quickstart
- [docs/architecture.md](architecture.md) — Hybrid Path C stack and workspace crate boundaries
- [docs/szvd-format.md](szvd-format.md) — `.szvd` v1 container specification
- [docs/faq.md](faq.md) — Player FAQ and legal/clean-room policy
