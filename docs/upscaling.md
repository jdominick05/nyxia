# Nyxia Temporal Upscaling & AMD FidelityFX SDK 2.x

Nyxia provides a clean-room temporal upscaling seam (`crates/nyxia-app/src/upscale.rs`) paired with GPU-compute Vulkan 1.3 acceleration (`crates/nyxia-app/src/gpu_upscale.rs`, currently exercised by `nyxia-bench.szvd`) designed around the **AMD FidelityFX SDK 2.x** contract. Nyxia intentionally skips legacy spatial and early temporal tiers (FSR 1 / FSR 2) and targets:

- **Off** — Native render resolution (no temporal upscaling).
- **Built-in Temporal** (`UpscalerBackend::BuiltInTemporal`) — Clean-room deterministic motion-reprojected temporal accumulator with Halton(2, 3) sub-pixel jitter, 3x3 neighborhood color-clamping, and optional contrast-preserving sharpening. Works out-of-the-box with zero external DLLs.
- **AMD FidelityFX FSR 3.1.5** (`UpscalerBackend::Fsr315`) — Temporal upscaling plus optional Optical Flow / Frame Generation (`frame_gen_enabled`) backed by `FrameGenSynthesizer` (`t = 0.5` motion-compensated midpoint synthesis).
- **AMD FidelityFX FSR 4 (ML)** (`UpscalerBackend::Fsr4`) — Clean-room `Fsr4TemporalUpscaler` (Lanczos-2 spatial reconstruction, RCAS contrast-adaptive sharpening, and tier-quantized temporal weighting) with PCI-aware adapter classification (`Fsr4Tier::classify_with_pci`):
  - **FP8 Tier** (`Fp8Rdna4`) on AMD RDNA 4 (e.g. Radeon RX 9070 XT, `0x1002:0x7550..=0x755F`)
  - **INT8 Compute Tier** (`Int8Compute`) on AMD RDNA 3 (e.g. Radeon RX 7900 XTX, `0x1002:0x7440..=0x748F`), RDNA 2 (`0x1002:0x73A0..=0x73FF`), and NVIDIA (e.g. Turing/Ada/Blackwell) / Intel / generic Vulkan 1.3 adapters

> [!NOTE]
> **Current Integration Status (`v0.1.0-alpha.7+`):**
> - **Dynamic SDK probing is live:** `crates/nyxia-app/src/ffx_ffi.rs` probes and loads external MIT FidelityFX SDK 2.x libraries and queries available versions via `ffxQuery`.
> - **Live host `ffxDispatch` is not yet wired:** `FidelityFxUpscaler::upscale()` currently routes to the clean-room Rust fallback (`Fsr4TemporalUpscaler` for `Fsr4`, `BuiltInTemporalUpscaler` otherwise) rather than dispatching into an external SDK GPU context.
> - **Benchmark & 3D demo scope:** `GpuUpscalePipelines` executes temporal reprojection, FSR 4 Lanczos-2 + RCAS, and FSR 3.1.5 Frame Generation on Vulkan 1.3 compute inside `nyxia-bench.szvd` (`crates/nyxia-app/src/bench/`). The `--homebrew-3d-demo` runner exercises the `TemporalUpscaler` seam directly. Integration of host-side upscaling/FidelityFX dispatch into live commercial guest titles is planned for **`v0.1.0-alpha.9`** (see [docs/roadmap.md](roadmap.md)).

## Quality Presets

| Preset | Scale Factor | Example (`256x256` display) |
|---|---|---|
| `Native AA` | 1.0x | `256x256` -> `256x256` |
| `Quality` | 1.5x | `170x170` -> `256x256` |
| `Balanced` | 1.7x | `150x150` -> `256x256` |
| `Performance` | 2.0x | `128x128` -> `256x256` |

## `TemporalInputs` Contract

Every frame rendered for temporal upscaling provides:

- `color_rgba8`: Jittered render-resolution color buffer (`render_size` RGBA8)
- `depth_r32f`: Render-resolution linear/normalized depth (`render_size` R32F)
- `motion_vectors_rg32f`: 2D screen-space displacement in render pixels (`curr_px - prev_px`, `render_size` RG32F)
- `jitter_px`: Halton(2, 3) sub-pixel offset in `[-0.5, 0.5)` render pixels
- `render_size` / `display_size`: Internal and output dimensions
- `delta_time_ms`: Frame delta in milliseconds
- `reset`: Discontinuity / first-frame history reset flag
- `sharpness`: Contrast-preserving sharpen strength (`0.0..=1.0`)

## Drop-in Official MIT FidelityFX SDK 2.x Libraries & C ABI Loader

`crates/nyxia-app/src/ffx_ffi.rs` implements a clean-room dynamic FFI loader (`FidelityFxLibrary` + `FfxLibraryProbe`) for the public MIT **AMD FidelityFX SDK 2.x** C ABI (`ffxCreateContext`, `ffxDestroyContext`, `ffxConfigure`, `ffxQuery`, `ffxDispatch`), using `LoadLibraryW`/`GetProcAddress`/`FreeLibrary` on Windows and `dlopen`/`dlsym`/`dlclose` on Unix.

At startup, Nyxia probes beside `nyxia-app.exe` and in `fidelityfx/` for official MIT-licensed AMD FidelityFX SDK 2.x runtime libraries:

- Windows: `amd_fidelityfx_vk_x64.dll`, `amd_fidelityfx_vk_loader_x64.dll`, `amd_fidelityfx_upscaler_dx12.dll`, or `ffx_fsr3upscaler_x64.dll`
- Linux: `libamd_fidelityfx_vk.so`

When a valid library is loaded, `FidelityFxLibrary::query_versions` queries available SDK versions via `ffxQuery` (`FFX_API_DESC_TYPE_GETVERSIONS`). Nyxia reports the probe status in **Settings -> Upscaling & Frame Generation (FidelityFX)** (`SDK 2.x FFI ready` vs `Clean-room fallback`) and routes cleanly through `BuiltInTemporalUpscaler` / `Fsr4TemporalUpscaler` without crashing.

## GPU-Compute Acceleration (`gpu_upscale.rs`) & FSR 3.1.5 Frame Generation

`GpuUpscalePipelines` (`crates/nyxia-app/src/gpu_upscale.rs`) executes temporal reprojection, FSR 4 Lanczos-2 + RCAS, and FSR 3.1.5 `t = 0.5` motion-compensated Frame Generation directly on the Vulkan 1.3 compute queue via `HostGpu` using `PhysicalStorageBuffer64` push-constant root descriptors inside `nyxia-bench.szvd`.

## Interactive Frame Pacing

Nyxia supports `Uncapped`, `60 FPS`, and `120 FPS` frame pacing (`FrameCapMode`) in Settings, the `Shift+Tab` overlay, and the live pop-out game window using `HostClock` deadline scheduling, avoiding coarse OS `Sleep(16)` timer-granularity stalls.

## Verification

Run the 3D rotating-geometry GFX10.3 temporal homebrew demo on Vulkan 1.3 with validation enabled:

```bash
cargo run --release -p nyxia-app -- --homebrew-3d-demo --validation --dump-png target/homebrew-actual/homebrew_3d_temporal.png
```

Run the GPU-compute upscaling and FSR 4/Frame Gen benchmark pages (`temporal` and `fsr4-fg`):

```bash
cargo run --release -p nyxia-app -- --bench --page fsr4-fg --validation
```
