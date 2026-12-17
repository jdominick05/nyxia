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
| **Built-in D3D12 Homebrew Demo** (`nyxia-app --homebrew-demo`) | Clean-Room Homebrew | **Playable** | AMD RDNA3 (Windows) · Mesa `llvmpipe` (Ubuntu 24.04 CI) | Exercises `nyxia-hle` PE32+ + `nyxia-d3d12` (`ID3D12Device`, `IDXGISwapChain3`, `FrameSink`, `XInput`) with `0` Vulkan validation errors. |
| **Built-in 3D Temporal GFX10.3 Demo** (`nyxia-app --homebrew-3d-demo`) | Clean-Room Homebrew | **Playable** | AMD RDNA3 (Windows) · Mesa `llvmpipe` (Ubuntu 24.04 CI) | Rotating 3D geometry with `GFX10.3 -> SPIR-V 1.6`, depth + motion vectors, and FidelityFX 2.x temporal upscaler seam (`0` Vulkan validation errors). |
| **Gantry GPU Smoke Proof** (`nyxia-app --smoke`) | Diagnostics | **Diagnostics Only** | AMD RDNA3 (Windows) · Mesa `llvmpipe` (Ubuntu 24.04 CI) | Mounts `.szvd` via `LayeredVfs`, verifies BLAKE3 integrity, compiles GFX10.3 compute shader, and verifies exact buffer readback. |
| **Open-Source D3D12 / GDK Bringup (DXBC SM5)** | Open-Source Bringup | **Boots** | Windows x86-64 · Linux `llvmpipe` | Pure-Rust DXBC SM5 → SPIR-V 1.6 triangle path and `D3D12SerializeRootSignature` verified; broader Win32/CRT/D3D12 coverage in active bringup. |
| **DXIL Shaders & Retail Xbox Series X|S Titles** | Retail / DXIL | **Nothing** | — | DXIL container detection is implemented; full DXIL translation and broader console kernel/DLL APIs are tracked under Milestone 4C+. |

---

## Reporting Compatibility Findings

- Only test and report **clean-room homebrew** or **legally dumped user-owned** software.
- Never attach or name commercial game dumps, keys, firmware, or shader captures (see [SECURITY.md](../SECURITY.md) and [docs/faq.md](faq.md)).
