# Nyxia

Clean-room `AGPL-3.0-or-later` runtime foundation consuming public MIT [Gantry](https://github.com/jdominick05/gantry) (`v0.1.0-alpha.1`).

Nyxia provides a seekable compressed virtual disk format (`.szvd`), stackable overlay VFS, neutral cross-platform host OS traits, and a Vulkan 1.3 shader execution path powered by `gfx10-spv` and `gantry-host`.

## Architecture

```mermaid
flowchart TD
    APP["nyxia-app<br/>(Runtime & --smoke runner)"]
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

## Workspace Crates

| Crate | Purpose |
|---|---|
| `crates/nyxia-vfs` | `TitleVfs` trait (`read_at` via lock-free positional OS I/O), `.szvd` v1 reader/writer, `LooseDirVfs`, `LayeredVfs` with delta overlays and whiteouts, and raw image adapter traits (`RawImageAdapter`, `XvdAdapter`). |
| `crates/nyxia-pack` | CLI tool for creating, patching, verifying, inspecting, and extracting `.szvd` v1 virtual disk containers. |
| `crates/nyxia-os` | Cross-platform neutral OS trait seam (`HostMemory`, `PageWatch`, `HostClock`, `HostThread`, `HostAudio`, `HostInput`) with Windows (`windows-sys`) and Linux (`libc`) implementations. |
| `crates/nyxia-app` | Headless runtime runner proving `.szvd` mount/verify -> `gfx10-spv` SPIR-V 1.6 compilation -> `VkHost` (`Box<dyn HostGpu>`) execution with Vulkan validation. |

## Quickstart

### Build & Test

Requires Rust **`1.88+`** (edition 2024):

```bash
cargo test --workspace
```

### `.szvd` Virtual Disk CLI (`nyxia-pack`)

See [docs/szvd-format.md](docs/szvd-format.md) for the exact binary layout.

```bash
# Pack a directory into a seekable Zstd virtual disk (128 KiB chunks by default)
cargo run --release -p nyxia-pack -- pack ./input_dir -o base.szvd --chunk-kib 128 --level 6

# Create a delta overlay against a base .szvd (unchanged chunks become zero-byte ParentRef)
cargo run --release -p nyxia-pack -- delta --base base.szvd ./updated_dir -o patch.szvd

# Verify header/footer CRC-32C, BLAKE3 Merkle tree, and chunk payloads
cargo run --release -p nyxia-pack -- verify base.szvd
cargo run --release -p nyxia-pack -- verify patch.szvd --base base.szvd

# Inspect container metadata and chunk statistics
cargo run --release -p nyxia-pack -- info base.szvd

# Extract base + stacked overlays into an output directory
cargo run --release -p nyxia-pack -- extract base.szvd --overlay patch.szvd -o ./out_dir
```

### End-to-End Smoke Proof (`nyxia-app`)

Packs a synthetic clean-room GFX10.3 compute shader into `.szvd`, mounts it via `LayeredVfs`, verifies BLAKE3 integrity, compiles GFX10.3 machine words to SPIR-V 1.6 via `gfx10-spv`, dispatches on `gantry_host::vkhost::VkHost` behind `Box<dyn HostGpu>`, and checks exact output buffer readback with `0` Vulkan validation errors:

```bash
cargo run --release -p nyxia-app -- --smoke --device 0 --validation
```

## Platform Roadmap

- **Windows-first shipping with strict trait isolation:** Slice 1 targets Windows as the primary shipping host while isolating every OS and GPU seam behind neutral traits (`nyxia-os` and `gantry-host-api`) from day one.
- **Portable distribution:** Single-binary portable executable distribution with no installer required.
- **Linux floor:** Ubuntu 24.04 (`x86_64-unknown-linux-gnu`) is verified in CI on every PR (`cargo test --workspace` + Mesa `llvmpipe` Vulkan validation).
- **GUI shell (Slice 2+):** Planned cross-platform `egui` desktop shell layered over `nyxia-app` and `HostGpu`, gated by headless visual PNG regression checks.
