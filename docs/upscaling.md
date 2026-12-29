# Nyxia Temporal Upscaling & AMD FidelityFX SDK 2.4

Nyxia provides a clean-room temporal upscaling seam (`crates/nyxia-app/src/upscale.rs`) paired with GPU-compute Vulkan 1.3 filters (`crates/nyxia-app/src/gpu_upscale.rs`, currently exercised by `nyxia-bench.szvd`) modeled on the **AMD FidelityFX SDK 2.x** C ABI. Nyxia skips legacy spatial and early temporal tiers (FSR 1 / FSR 2) and exposes four backend presets:

- **Off** — Native render resolution (no temporal upscaling).
- **Built-in Temporal** (`UpscalerBackend::BuiltInTemporal`) — Nyxia's own clean-room deterministic motion-reprojected temporal filter with Halton(2, 3) sub-pixel jitter, 3x3 neighborhood color-clamping, and optional contrast-preserving sharpening. Works out of the box with zero external DLLs.
- **FSR 3.1.5** (`UpscalerBackend::Fsr315`) — Preset entry aligned with the FidelityFX SDK 2.x contract; **currently runs Nyxia's own `BuiltInTemporalUpscaler` filter** (external `ffxDispatch` is not wired yet). The `FrameGenSynthesizer` midpoint filter (`t = 0.5`) is likewise Nyxia's own clean-room implementation, not AMD's optical-flow or ML frame generation.
- **FSR 4 (INT8/FP8)** (`UpscalerBackend::Fsr4`) — Preset entry aligned with FidelityFX SDK 2.x; **currently runs Nyxia's own clean-room `Fsr4TemporalUpscaler` filter** (Lanczos-2 spatial reconstruction, RCAS-style contrast-adaptive sharpening, and tier-quantized temporal weighting — not AMD's ML FSR 4 runtime) with PCI-aware adapter classification (`Fsr4Tier::classify_with_pci`):
  - **FP8 Tier** (`Fp8Rdna4`) on AMD RDNA 4 (e.g. Radeon RX 9070 XT, `0x1002:0x7550..=0x755F`)
  - **INT8 Compute Tier** (`Int8Compute`) on AMD RDNA 3 (e.g. Radeon RX 7900 XTX, `0x1002:0x7440..=0x748F`), RDNA 2 (`0x1002:0x73A0..=0x73FF`), and NVIDIA (e.g. Turing/Ada/Blackwell) / Intel / generic Vulkan 1.3 adapters

> [!IMPORTANT]
> **Current Integration Status:**
> - **Title sessions do not use the upscaler yet:** A launched game/title session does not run upscaling or frame generation today. The upscaling controls in **Settings -> Upscaling** and the `Shift+Tab` overlay currently affect only `--homebrew-3d-demo` and `nyxia-bench.szvd` (only **Frame pacing** applies to live title sessions).
> - **No `ffxDispatch` yet — present fallback is Nyxia's own filter:** Even when AMD-signed FidelityFX SDK 2.4 Vulkan DLLs are verified and loaded from `fidelityfx/`, `FidelityFxUpscaler::upscale()` does not create an SDK GPU context or call `ffxDispatch`; it always executes Nyxia's own built-in clean-room Rust filter (`Fsr4TemporalUpscaler` for `Fsr4`, `BuiltInTemporalUpscaler` otherwise).
> - **Verified SDK 2.4 probing only:** `crates/nyxia-app/src/ffx_ffi.rs` delegates to `nyxia_os::SignedLibraryLoader` to verify and load signed SDK 2.4 Vulkan DLLs from the fixed `fidelityfx/` folder on Windows and query available versions via `ffxQuery`. Host-side upscaling/FidelityFX dispatch into live title sessions is planned for **`v0.1.0-alpha.9`** (see [docs/roadmap.md](roadmap.md)).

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

## FidelityFX SDK 2.4 Vulkan Libraries, Verification & Licensing

`crates/nyxia-app/src/ffx_ffi.rs` defines clean-room `#[repr(C)]` bindings for the public **AMD FidelityFX SDK 2.4** Vulkan C ABI (`ffxCreateContext`, `ffxDestroyContext`, `ffxConfigure`, `ffxQuery`, `ffxDispatch`) and loads runtime libraries strictly through `nyxia_os::SignedLibraryLoader`.

### Recognized SDK 2.4 Vulkan Filenames

Nyxia recognizes only the three **AMD FidelityFX SDK 2.4** Vulkan DLLs inside the fixed `fidelityfx/` directory next to `nyxia-app.exe`:

- `amd_fidelityfx_loader_vk.dll` — entry-point loader DLL exporting the five C ABI functions
- `amd_fidelityfx_upscaler_vk.dll` — Vulkan upscaler effect provider DLL (optional companion)
- `amd_fidelityfx_framegeneration_vk.dll` — Vulkan frame-generation effect provider DLL (optional companion)

Older or non-Vulkan filenames (`amd_fidelityfx_vk_x64.dll`, `amd_fidelityfx_vk_loader_x64.dll`, `amd_fidelityfx_upscaler_dx12.dll`, `ffx_fsr3upscaler_x64.dll`, and `libamd_fidelityfx_vk.so`) are no longer probed because they are either nonexistent/misnamed, DirectX 12 only, superseded FSR 3.0 CMake builds with an incompatible C API, or unshipped Linux targets.

### Loading & Verification Rules

- **Fixed directory and full path only:** Nyxia checks only `<exe_dir>/fidelityfx/` using canonicalized full paths. It never loads from beside `nyxia-app.exe` directly, never searches the current working directory, and never resolves libraries through `PATH` or the default OS search path. Relative paths, parent-directory traversal (`..`), nested subdirectories, and escaping symlinks are refused.
- **Windows (`WinVerifyTrust` + `LoadLibraryExW`):** Before loading any DLL, `nyxia-os` pins the file handle (`FILE_SHARE_READ`), verifies its Authenticode signature with `WinVerifyTrust` (`WINTRUST_ACTION_GENERIC_VERIFY_V2`), and checks that the leaf signing certificate belongs to AMD (`Advanced Micro Devices`, as in SDK 2.4.0, or the legal name with `Inc.`). Verified files are then loaded by full path with `LoadLibraryExW` using `LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32` so dependent DLL resolution stays restricted to `fidelityfx/` and `%SystemRoot%\System32`. Any unsigned, untrusted, or foreign-signed file (including any companion effect DLL in `fidelityfx/`) is refused with a clear message and Nyxia uses its own built-in filter.
- **Linux and macOS:** AMD FidelityFX SDK 2.4 does not distribute native Linux or macOS shared libraries. On Linux and macOS, `nyxia-os` enforces the same path checks and returns an unsupported-platform fallback so Nyxia always uses its own built-in filter.

When a verified `amd_fidelityfx_loader_vk.dll` loads on Windows and exports all five C ABI symbols, `FidelityFxLibrary::query_versions` queries available SDK versions via `ffxQuery` (`FFX_API_DESC_TYPE_GETVERSIONS`). **Settings -> Upscaling** reports the probe status (verified loader, refused library with reason, Windows-only platform note, or missing SDK) and notes that title sessions do not use the upscaler yet and that the fallback is Nyxia's own filter.

### License Distinction (No Bundling Here)

In the AMD FidelityFX SDK license file (`docs/license.md` in `GPUOpen-LibrariesAndSDKs/FidelityFX-SDK`), the SDK headers and API source files are under the MIT License, whereas the prebuilt signed runtime libraries fall under the default license of that file (permission to redistribute free of charge in binary form with required notices and disclaimers, and no reverse engineering, decompilation, or disassembly). Nyxia does not bundle or download any FidelityFX SDK binaries, and this document states no legal conclusion on redistribution or bundling.

## GPU-Compute Filters (`gpu_upscale.rs`) & Capability Bench

`GpuUpscalePipelines` (`crates/nyxia-app/src/gpu_upscale.rs`) runs Nyxia's own clean-room Vulkan 1.3 compute filters — temporal reprojection, Lanczos-2 + RCAS sharpening (`fsr4-fg`), and `t = 0.5` motion-compensated midpoint synthesis — via `HostGpu` using `PhysicalStorageBuffer64` push-constant root descriptors inside `nyxia-bench.szvd`. These shaders are Nyxia's own clean-room implementations, not AMD FidelityFX SDK shader binaries.

## Interactive Frame Pacing

Nyxia supports `Uncapped`, `60 FPS`, and `120 FPS` frame pacing (`FrameCapMode`) in Settings, the `Shift+Tab` overlay, and the live pop-out game window using `HostClock` deadline scheduling, avoiding coarse OS `Sleep(16)` timer-granularity stalls. Frame pacing applies to active and newly launched title sessions.

## Verification

Run the 3D rotating-geometry GFX10.3 temporal homebrew demo on Vulkan 1.3 with validation enabled:

```bash
cargo run --release -p nyxia-app -- --homebrew-3d-demo --validation --dump-png target/homebrew-actual/homebrew_3d_temporal.png
```

Run the GPU-compute upscaling and `fsr4-fg` benchmark pages (`temporal` and `fsr4-fg`):

```bash
cargo run --release -p nyxia-app -- --bench --page fsr4-fg --validation
```
