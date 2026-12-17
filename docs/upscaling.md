# Nyxia Temporal Upscaling & AMD FidelityFX SDK 2.x

Nyxia provides a clean-room temporal upscaling seam (`crates/nyxia-app/src/upscale.rs`)
designed around the **AMD FidelityFX SDK 2.x** contract. Nyxia intentionally
skips legacy spatial and early temporal tiers (FSR 1 / FSR 2) and targets:

- **Off** — Native render resolution (no temporal upscaling).
- **Built-in Temporal** (`UpscalerBackend::BuiltInTemporal`) — Clean-room
  deterministic CPU/GPU-compatible motion-reprojected temporal accumulator with
  Halton(2, 3) sub-pixel jitter, 3x3 neighborhood color-clamping, and optional
  contrast-preserving sharpening. Works out-of-the-box with zero external DLLs.
- **AMD FidelityFX FSR 3.1.5** (`UpscalerBackend::Fsr315`) — Temporal upscaling
  plus optional Optical Flow / Frame Generation (`frame_gen_enabled`).
- **AMD FidelityFX FSR 4 (ML)** (`UpscalerBackend::Fsr4`) — Automatically
  classifies the active Vulkan 1.3 adapter into:
  - **FP8 Tier** on AMD RDNA 4 (Radeon RX 9000 series)
  - **INT8 Compute Tier** on AMD RDNA 3 (RX 7000), RDNA 2 (RX 6000), and
    generic Vulkan 1.3 adapters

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
- `motion_vectors_rg32f`: 2D screen-space displacement in render pixels
  (`curr_px - prev_px`, `render_size` RG32F)
- `jitter_px`: Halton(2, 3) sub-pixel offset in `[-0.5, 0.5)` render pixels
- `render_size` / `display_size`: Internal and output dimensions
- `delta_time_ms`: Frame delta in milliseconds
- `reset`: Discontinuity / first-frame history reset flag
- `sharpness`: Contrast-preserving sharpen strength (`0.0..=1.0`)

## Drop-in Official MIT FidelityFX SDK 2.x Libraries

At startup, Nyxia probes beside `nyxia-app.exe` and in `fidelityfx/` for
official MIT-licensed AMD FidelityFX SDK 2.x runtime libraries:

- Windows: `amd_fidelityfx_vk_x64.dll` or `ffx_fsr3upscaler_x64.dll`
- Linux: `libamd_fidelityfx_vk.so`

If no external SDK library is present, Nyxia reports the probe status in
**Settings -> Upscaling & Frame Generation (FidelityFX)** and gracefully falls
back to `Built-in Temporal` without crashing.

## Interactive Frame Pacing

Nyxia supports `Uncapped`, `60 FPS`, and `120 FPS` frame pacing (`FrameCapMode`)
in Settings and the live Emulation Viewport using `HostClock` deadline
scheduling, avoiding coarse OS `Sleep(16)` timer-granularity stalls.

## Verification

Run the 3D rotating-geometry GFX10.3 temporal homebrew demo on Vulkan 1.3 with
validation enabled:

```bash
cargo run --release -p nyxia-app -- --homebrew-3d-demo --validation --dump-png target/homebrew-actual/homebrew_3d_temporal.png
```
