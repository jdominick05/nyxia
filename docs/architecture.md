# Nyxia Architecture

Nyxia is a clean-room `AGPL-3.0-or-later` Xbox Series X|S (Gen9) emulator workspace built in Rust on top of the MIT-licensed [Gantry](https://github.com/jdominick05/gantry) GPU core (`v0.1.0-alpha.1`).

See [README.md](../README.md) for the player-facing overview and [docs/roadmap.md](roadmap.md) for upcoming milestones.

---

## Hybrid Path C Emulator Stack

Nyxia owns what determines compatibility, storage efficiency, portability, and legal cleanliness—while leveraging host CPU translation where available instead of spending years writing a bespoke x86-64-to-ARM64 JIT from scratch:

```mermaid
flowchart TD
    Title["User-Owned Decrypted Title<br/>(Loose Dir / Raw Image / .szvd Container)"] --> VFS["Unified TitleVfs Trait<br/>(nyxia-vfs)"]
    VFS --> HLE["Clean-Room Console / Win64 HLE (Planned: nyxia-hle)<br/>HostMemory | PageWatch | HostThread | HostClock | HostAudio | HostInput"]
    HLE --> CPU["CPU Execution Layer (Pluggable)<br/>x86-64 Native | Windows ARM64EC + Prism | macOS Rosetta 2 | Linux/Android FEX-Emu"]
    HLE --> D3D["D3D12 Command & Shader Bridge (Planned: nyxia-d3d12)"]
    D3D --> GPU["Gantry GPU Core (Pinned MIT Dependency)<br/>gfx10-spv + gantry-host-api (HostGpu)"]
    GPU --> VK["VkHost (gantry-host, Vulkan 1.3)<br/>Verified in CI: llvmpipe · Target GPUs: AMD RDNA / NVIDIA / Intel / Turnip"]
    GPU -. "Future" .-> MTL["Future MetalHost (Apple Silicon Metal 3)"]
```

---

## Current Workspace Crate Boundaries

The implemented foundation enforces strict module and license boundaries from day one:

```mermaid
flowchart TD
    APP["nyxia-app<br/>(Portable egui GUI, --smoke & --dump-ui-png)"]
    PACK["nyxia-pack<br/>(CLI: pack / delta / verify / info / extract)"]
    VFS["nyxia-vfs<br/>(TitleVfs, .szvd v1, LooseDirVfs, LayeredVfs)"]
    OS["nyxia-os<br/>(HostMemory, PageWatch, HostClock, HostThread/Audio/Input)"]
    SPV["gfx10-spv (MIT)<br/>(GFX10.3 -> SPIR-V 1.6)"]
    API["gantry-host-api (MIT)<br/>(Box&lt;dyn HostGpu&gt;)"]
    VK["gantry-host (MIT)<br/>(Vulkan 1.3 VkHost)"]

    APP --> VFS
    APP --> OS
    APP --> SPV
    APP --> API
    APP --> VK
    PACK --> VFS
    VK --> API
    VK --> SPV
```

### Workspace Crates

| Crate / Module | Status | Responsibility |
|---|---|---|
| `crates/nyxia-vfs` | Implemented | `TitleVfs` trait (`read_at` via lock-free positional OS I/O), `.szvd` v1 reader/writer, `LooseDirVfs`, `LayeredVfs` with delta overlays and whiteouts, and raw image adapter traits (`RawImageAdapter`, `XvdAdapter`). |
| `crates/nyxia-pack` | Implemented | Standalone CLI tool for creating, patching (`delta`), verifying, inspecting (`info`), and extracting `.szvd` v1 virtual disk containers. |
| `crates/nyxia-os` | Implemented | Cross-platform neutral OS trait seam: `HostMemory`, `PageWatch`, and `HostClock` implemented for Windows (`windows-sys`) and Linux (`libc`, with Linux `PageWatch` currently a Slice 2+ stub); `HostThread`, `HostAudio`, and `HostInput` are trait-only stubs planned for Slice 2+. |
| `crates/nyxia-app` | Implemented | Portable `egui`/`eframe` desktop shell (`config.rs`, `library.rs`, `jobs.rs`, `theme.rs`, `ui.rs`), deterministic headless software UI rasterizer (`--dump-ui-png`), and Slice 1 `.szvd` → `gfx10-spv` → `VkHost` `--smoke` runner. |
| `crates/nyxia-hle` | Planned | Clean-room console kernel, Win64, audio, input, and storage high-level emulation over `nyxia-os` and `nyxia-vfs`. |
| `crates/nyxia-d3d12` | Planned | Console D3D12-family command and shader-container translation onto `gfx10-spv` and `HostGpu`. |

---

## Strict Dependency & Clean-Room Rules

- **Versioned MIT Gantry boundary:** `nyxia-app` (and planned `nyxia-d3d12`) depend only on tagged MIT Gantry crates (`gfx10-spv`, `gantry-host-api`, `gantry-host` at `v0.1.0-alpha.1` in `Cargo.toml`). Emulator-specific logic never leaks back into Gantry.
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
