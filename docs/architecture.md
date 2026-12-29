# Nyxia Architecture

Nyxia is a clean-room `AGPL-3.0-or-later` Xbox Series X|S (Gen9) emulator workspace built in Rust on top of the MIT-licensed [Gantry](https://github.com/jdominick05/gantry) GPU core (pinned in `Cargo.toml` / `Cargo.lock` at `af840949b69e0e730ed4ad0874affe050855827f`).

See [README.md](../README.md) for the player-facing overview, [docs/compatibility.md](compatibility.md) for compatibility status, and [docs/roadmap.md](roadmap.md) for upcoming milestones.

---

## Hybrid Path C Emulator Stack

Nyxia owns what determines compatibility, storage efficiency, portability, and legal cleanliness—while leveraging host CPU execution/translation where available instead of writing a bespoke x86-64-to-ARM64 JIT from scratch:

```mermaid
flowchart TD
    Title["User-Owned Title (Loose Dir / Raw Image / .szvd Container)"] --> VFS["Unified TitleVfs Trait (nyxia-vfs)"]
    VFS --> HLE["Clean-Room Console / Win64 HLE (nyxia-hle) over nyxia-os"]
    HLE --> CPU["CPU Execution Layer (x86-64 Native / Prism / Rosetta 2 / FEX-Emu)"]
    HLE --> D3D["D3D12.X & DXGI Bridge (nyxia-d3d12)"]
    D3D --> GPU["Gantry GPU Core (Pinned MIT: gfx10-spv + gantry-host-api)"]
    GPU --> VK["VkHost (gantry-host, Vulkan 1.3 · AMD RDNA / NVIDIA / Intel / llvmpipe CI)"]
    D3D --> PRESENT["NativeSwapchainPresenter (Zero-Readback) + FrameSink Fallback"]
    PRESENT --> WIN["Pop-Out Game Window, Overlay & Perf HUD (nyxia-app)"]
    GPU -. "Future" .-> MTL["Future MetalHost (Apple Silicon Metal 3)"]
```

---

## Workspace Crate Boundaries & Submodule Layout

The workspace enforces strict crate and license boundaries across six Rust crates, with large subsystems split into cohesive submodules and thin `lib.rs` / `mod.rs` entry points:

```mermaid
flowchart TD
    APP["nyxia-app (egui Shell, Pop-Out Window, Overlays, Cache, Bench, CLI)"]
    PACK["nyxia-pack (CLI: pack / delta / verify / info / extract)"]
    HLE["nyxia-hle (PE32+ Loader, Kernel/Win32/UCRT, GDK, GameCore, DirectStorage, Audio)"]
    D3D["nyxia-d3d12 (Win64/Xbox COM D3D12, DXGI, GFX10 Swizzle, DXBC/DXIL/NOBC-FSSM, Cache)"]
    VFS["nyxia-vfs (TitleVfs, .szvd v1, Chunk Cache, LooseDirVfs, LayeredVfs)"]
    OS["nyxia-os (HostMemory, Physical Sections, PageWatch, Clock, Thread, Sync, Audio, Input)"]
    SPV["gfx10-spv (MIT: GFX10.3 to SPIR-V 1.6)"]
    API["gantry-host-api (MIT: HostGpu Trait)"]
    VK["gantry-host (MIT: Vulkan 1.3 VkHost)"]

    APP --> VFS
    APP --> OS
    APP --> HLE
    APP --> D3D
    APP --> SPV
    APP --> API
    APP --> VK
    PACK --> VFS
    HLE --> VFS
    HLE --> OS
    D3D --> SPV
    D3D --> API
    VK --> API
    VK --> SPV
```

### `crates/nyxia-vfs` — Virtual Filesystem & `.szvd` v1 Storage

Read-only title filesystem abstraction, streaming container reader/writer, and bounded chunk caching:

| Module | Responsibility |
|---|---|
| `vfs.rs`, `path.rs`, `error.rs` | `TitleVfs` trait (`read_at` via lock-free positional OS I/O), normalized VFS paths, and typed errors. |
| `szvd.rs`, `szvd_pipeline.rs`, `crc32c.rs`, `progress.rs` | `.szvd` v1 streaming multi-threaded packer/reader, CRC-32C framing, BLAKE3 Merkle verification, and progress reporting. |
| `chunk_cache.rs` | Bounded, thread-safe, single-flight decompressed chunk cache (`384 MiB` default per reader; overridden via `NYXIA_VFS_CHUNK_CACHE_MB`, clamped to `4096 MiB`). |
| `loose.rs`, `layered.rs`, `adapter.rs` | `LooseDirVfs`, `LayeredVfs` with delta overlays and whiteouts, and raw image adapter traits (`RawImageAdapter`, `XvdAdapter`). |

### `crates/nyxia-pack` — Standalone Archive CLI

Thin CLI binary (`src/main.rs`) wrapping `nyxia-vfs` for `pack`, `delta`, `verify`, `info`, and `extract` operations (including Windows icon resource embedding via `build.rs`).

### `crates/nyxia-os` — Cross-Platform Neutral Host OS Layer

Pure Rust OS trait seam with zero Win32 or POSIX types in public signatures:

| Module | Responsibility |
|---|---|
| `memory.rs`, `physical.rs`, `watch.rs` | `HostMemory`, physical backing sections for `XMem` aliasing, and `PageWatch` dirty-page tracking (Windows `MEM_WRITE_WATCH`; Linux `>= 6.7` `userfaultfd` `UFFD_FEATURE_WP_ASYNC` + `PAGEMAP_SCAN` with `Unsupported` fallback to hashing; macOS `PageWatch` stubbed). |
| `clock.rs`, `thread.rs`, `sync.rs` | `HostClock`, `HostThread`, `HostEvent`, `HostSemaphore`, `HostMutex`, and `AddressWaitTable`. |
| `audio.rs`, `input.rs`, `library.rs` | `RingBufferAudio` (+ Windows `winmm` playback), `VirtualInput` (+ 4-slot Windows XInput polling and keyboard merging), and `SignedLibraryLoader` / `LoadedLibrary` (Windows `WinVerifyTrust` + `LoadLibraryExW` confined to a fixed directory; Linux/macOS unsupported-platform fallback). |
| `windows/`, `linux/`, `macos.rs`, `stubs.rs`, `error.rs` | Platform backends (`windows-sys`, `libc`) and shared error types. |

### `crates/nyxia-hle` — PE32+ Loader & Console / Win64 HLE

Clean-room loader, kernel, Win32, GDK, GameCore, storage, and audio subsystems:

| Module / Subtree | Responsibility |
|---|---|
| `pe.rs`, `loader.rs`, `modules.rs`, `audit.rs`, `tls.rs`, `tls_bridge.rs`, `seh.rs`, `exception_dispatch.rs` | PE32+ (AMD64) parser and loader, recursive `.szvd` DLL resolution, delay-load imports, `LaunchPlan` / dry-run auditing, static/dynamic TLS, `.pdata` unwinding, and VEH / guest exception dispatch. |
| `kernel/` (`exports.rs`, `fs.rs`, `memory.rs`, `sync.rs`, `threads.rs`, `abi/{crt,fs,memory,misc,sync,threads}.rs`) | `KernelContext`, Win64 threads/sync/virtual memory, and sandboxed writable console virtual drives (`settings:`, `t:`, `p:`, `pls:`) alongside read-only `TitleVfs`. |
| `ucrt/` (`convert`, `filesystem`, `heap`, `locale`, `math`, `runtime`, `stdio`, `string`, `time`) | Universal C Runtime export shims. |
| `win32_extra/` (`com_registry`, `common`, `console_except`, `exports`, `fs`, `locale`, `process`, `time_memory`) | Extended Win32, registry/COM helpers, process/time/memory, and console/exception shims. |
| `gdk/` (`runtime`, `system`, `task_queue`, `async_ops`, `user`, `providers_system`, `provider_{async,display,gamesave,package,speech,storage,store,user,user_device}.rs`) | Full offline Xbox GDK runtime and `QueryApiImpl` providers: `XSystem`, `XGame`, `XNetworking`, `XUser`, `XUserDevice`, `XAsync`, composite `XTaskQueue`, `XPersistentLocalStorage`, `XGameSave`, `XPackage`, `XStore`, `XDisplay`, and `XSpeechSynthesizer`. |
| `gamecore/` (`d3d12_xs`, `gameinput`, `xg_types`, `xg_xs`, `xmem`) | `d3d12_xs` bootstrap, live `IGameInput` device enumeration and reading history, `xg_xs` packed-tail-first reverse-mip tiling/address computer, and `XMem` physical-page backing/aliasing with `MEM_PHYSICAL` placeholder replacement. |
| `dstorage.rs` | Clean-room `IDStorageFactory` / `IDStorageFactoryX2` / `IDStorageQueueX` backed by `TitleVfs` (zlib decompression + deferred physical-page transfers; BCPack texture decompression not yet implemented). |
| `audio_dsp.rs`, `wasapi.rs`, `xaudio2.rs` | `XAudio2` over `RingBufferAudio`, headless WASAPI + Spatial Audio COM HLE, `IAcpHal`, `XDsp`, and headless `XApu` command/result FIFO completion queue. |
| `user32.rs`, `winrt.rs`, `winsock.rs`, `winhttp.rs`, `media.rs`, `etw_crypt.rs`, `threadpool.rs`, `handles.rs`, `heap.rs`, `exports.rs`, `guest_abi.rs`, `trace.rs`, `error.rs` | Window/message loop, WinRT, offline-safe Winsock2/WinHTTP, Media Foundation, ETW/crypto stubs, threadpool, handle/heap tables, export registry, and bounded HLE tracing. |

### `crates/nyxia-d3d12` — D3D12.X COM Bridge, Shader Translator & Presenter

Win64 and Xbox-origin COM bridge over `Arc<dyn gantry_host_api::HostGpu>` and `gfx10-spv`:

| Module / Subtree | Responsibility |
|---|---|
| `device/` (`descriptors`, `pipelines`, `resources`, `sync`, `vtable`, `xbox_slots`), `xbox_device.rs`, `device_registry.rs`, `device_stubs.rs` | `ID3D12Device` + Xbox extensions, 16-byte CBV register stride encoding, descriptor heaps/copies, placed resources (Gantry RFC 0021), and PSO creation with VS `ISGN`/`ISG1` input semantic matching. |
| `cmdlist/` (`barriers`, `copy`, `draws`, `queries`, `readback`, `recording`, `roots`, `uma`, `vtable`, `xbox_slots`), `enhanced_barriers.rs`, `command_signature.rs` | Command recording, Xbox Enhanced Barriers (slot 146), bottom-of-pipe writes/waits, `CopyMemoryToMemoryX` (slot 62), `RECTLIST`/`QUADLIST` topologies, and UMA auto-import. |
| `queue/` (`completion`, `diag`, `present`, `submit`, `vm_map`, `vtable`), `fence.rs`, `query_heap.rs`, `allocator.rs`, `heap.rs`, `placement.rs` | Queue submission, timeline-fence retirement, `ID3D12CommandQueue::UpdatePageMappingsX` (slot 31), and heap/placement tracking. |
| `resource/` (`gfx10_swizzle`, `upload`, `xbox_texture`, `dual_depth_uav`, `vtable`) | Non-XOR AMD GFX10/RDNA2 swizzle detiling (`SW_256B`, `SW_4KB`, `SW_64KB`, 2D thin + 3D thick), `XboxTextureGuestBacking`, pooled staging uploads, fast tiled-zero pre-check, adaptive hot/cold scanning for unmapped UMA textures, and dual depth-stencil UAV plane splitting. |
| `dxgi/` (`adapter`, `factory`, `frame_sink`, `readback`, `stubs`, `swapchain`, `swapchain_vtable`, `types`), `native_present.rs` | `IDXGIFactory4` / `IDXGISwapChain3`, `FrameSink` + `AsyncReadbackRing`, and zero-readback GPU-resident `NativeSwapchainPresenter` (1:1 copy fast path + letterboxed fullscreen blit). |
| `dxil/` (`audit`, `cfg`, `consts`, `inline`, `ir`, `values`, `bitcode/*`, `emit/*`), `dxil_cfg/*`, `dxil_ops.rs`, `dxil_i64.rs`, `dxil_console_alu.rs`, `dxil_console_mem.rs`, `dxil_scan.rs` | Clean-room LLVM 3.7 bitcode DXIL SM 6.0+/6.6 parser, structured CFG/loop/switch recovery, `ResourceDescriptorHeap[]` bindless emitter, and offline DXIL scanner. |
| `nobc_fssm/` (`unpack`, `root_layout`, `stage_io`, `inline_samplers`, `isa_patch`, `diag`), `dxbc.rs` | Stripped `NOBC` / `XBCH` v3 / `FSSM` v0x101 GFX10.3 unpacker, inline constant `SQ_IMG_SAMP` lowering via `StaticSamplerSite`, stage I/O validation, and pure-Rust DXBC SM5 → SPIR-V 1.6 bridge. |
| `shader.rs`, `shader_cache.rs`, `shader_disk_cache.rs`, `session_host.rs`, `pipeline.rs`, `root_sig.rs`, `blob.rs`, `com.rs`, `guest_abi.rs`, `renderdoc.rs`, `trace/*`, `types/*` | `NYXS` GFX10.3 → `gfx10-spv` bridge, compressed `.spvcache` v3 (`NYXSPVC\0`) disk cache with negative/budget entries, `SessionHostGpu` resource tracking, opt-in RenderDoc hook, and bounded D3D12 tracing. |

### `crates/nyxia-app` — Desktop Shell, Pop-Out Window & CLI Runners

Portable `egui`/`eframe` desktop application, live title host, caching, benchmark, and headless diagnostics:

| Module / Subtree | Responsibility |
|---|---|
| `main.rs`, `config.rs`, `library.rs`, `artwork.rs`, `theme.rs`, `jobs.rs`, `updater.rs`, `version.rs` | Entry point, portable `nyxia-config.json` (beside exe), library scanning/covers, 8 Dark/Light themes, background jobs, and SHA-256-verified in-place updater. |
| `ui/` (`app`, `launch`, `library`, `modals`, `packer`, `settings`, `sidebar`, `updates`, `url`, `widgets`) | Desktop shell tabs, `.szvd` packer UI, Settings (shader cache inspection/clearing, offline `Nyxia User` profile, keyboard-to-gamepad input mapping, upscaler probe status). |
| `game_window.rs`, `native_surface.rs`, `overlay.rs`, `perf_hud.rs`, `input_mapping.rs` | Chrome-free pop-out game window (`--launch`), native Vulkan surface synchronization with readback gating, startup shader/pipeline progress screen, `Shift+Tab` overlay, 3-tier `F3` perf HUD, `F11`/`Alt+Enter` fullscreen, `F12` PNG screenshots, and configurable keyboard-to-gamepad mapping. |
| `runtime/` (`cache`, `context`, `launch`, `session`, `homebrew`), `pipeline_cache.rs` | Live guest execution session manager, `VkPipelineCache` persistence, `.spvcache` v3 persistence with 30 s background checkpoints, and teardown coordination. |
| `bench/` (`suite`, `session`, `pages`, `extra_pages`, `runner`, `bvh`, `dxil`, `gfx10`, `szvd`, `diagnostics`, `types`) | Bundled 10-page `nyxia-bench.szvd` showcase with 100-frame warmed-up median/P95 timing and privacy-safe hardware report export. |
| `upscale.rs`, `gpu_upscale.rs`, `ffx_ffi.rs` | Clean-room temporal upscaling filters, `GpuUpscalePipelines` compute shaders (used by `nyxia-bench.szvd`), and verified FidelityFX SDK 2.4 Vulkan DLL loader/probe via `nyxia-os::SignedLibraryLoader` (no title-session dispatch yet; see [docs/upscaling.md](upscaling.md)). |
| `boot_cli/` (`probe`, `frames`, `summary`, `veh`, `vfs`), `boot_summary.rs`, `dxil_scan_cli.rs`, `smoke.rs`, `demo3d.rs`, `headless_png.rs` | `--boot-probe`, `--audit-imports`, `--dry-run-boot`, `--scan-dxil`, `--smoke`, `--homebrew-demo`, `--homebrew-3d-demo`, and `--dump-ui-png`. |

---

## Graphics, Caching & Presentation Bridges

- **Zero-Copy Presentation (`NativeSwapchainPresenter`):** `nyxia-d3d12/src/native_present.rs` renders directly into Gantry's platform-neutral Vulkan swapchain via a 1:1 copy fast path or an aspect-ratio-preserving letterboxed fullscreen blit—avoiding GPU-to-CPU readback during normal gameplay. When `F3` HUD/screenshots or `--dump-*-frame` flags are active, the window falls back cleanly to `FrameSink` / `AsyncReadbackRing`.
- **Two-Tier Persistent Warm-Boot Cache:**
  - **`.spvcache` v3 (`NYXSPVC\0`):** Zstd-compressed, BLAKE3-checksummed, build-fingerprinted disk cache storing compiled SPIR-V modules (including inline static sampler metadata) plus negative (`Failed`) and budget-exceeded (`ExceededBudget`) entries. Flushed on teardown and every `30 s` via background checkpointing.
  - **`VkPipelineCache`:** Driver-specific serialized Vulkan pipeline cache validated against device vendor/device/UUID headers and persisted atomically on session stop, and during the session after enough new driver compile time.
- **Xbox UMA & GFX10 Swizzle Handling:** `nyxia-d3d12/src/resource/` pairs clean-room AMD GFX10/RDNA2 non-XOR swizzle detiling (`SW_256B_S/D`, `SW_4KB_S/D`, `SW_64KB_S/D`, including 3D thick `S3` variants) with pooled staging buffers, fast tiled-zero pre-checks, and adaptive hot/cold scanning so streaming dynamic textures stay responsive without starving CPU time.
- **Shader Paths:**
  - `NOBC` / `XBCH` v3 / `FSSM` v0x101 native GFX10.3 shaders lowered via `gfx10-spv` (with inline `SQ_IMG_SAMP` static sampler lowering).
  - Clean-room `NYXS` GFX10.3 packages compiled via `gfx10-spv`.
  - Pure-Rust DXBC SM5 and LLVM 3.7 bitcode DXIL SM 6.0+/6.6 (`ResourceDescriptorHeap[]` bindless) → SPIR-V 1.6.

---

## Strict Dependency & Clean-Room Rules

- **Versioned MIT Gantry boundary:** `nyxia-d3d12` and `nyxia-app` depend only on pinned MIT Gantry crates (`gfx10-spv`, `gantry-host-api`, `gantry-host` at `rev = "af840949b69e0e730ed4ad0874affe050855827f"` in `Cargo.toml`). Emulator-specific logic never leaks back into Gantry.
- **OS trait isolation:** `nyxia-os` exposes pure Rust traits and typed errors so Windows, Linux, and future platforms share identical upper-layer contracts.
- **Clean-room provenance:** All crates and specifications (including [docs/szvd-format.md](szvd-format.md)) are original clean-room implementations; third-party dependencies are tracked in [THIRD_PARTY.md](../THIRD_PARTY.md).

---

## Developer Smoke Proof (`nyxia-app --smoke`)

`nyxia-app --smoke` exercises the core pipeline end to end without external assets:

1. Packs a hand-assembled, clean-room GFX10.3 compute shader into a `.szvd` container using `SzvdWriter`.
2. Mounts it through `LayeredVfs` and verifies BLAKE3 integrity.
3. Translates GFX10.3 machine words to SPIR-V 1.6 via `gfx10_spv`.
4. Submits the compute pipeline to `gantry_host::vkhost::VkHost` behind `Box<dyn HostGpu>` and verifies exact output buffer readback with `0` Vulkan validation errors.

```bash
cargo run --release -p nyxia-app -- --smoke --device 0 --validation
```

> **Windows tip:** If third-party implicit Vulkan layers (overlays, capture hooks) interfere with `VK_LAYER_KHRONOS_validation`, run with `VK_LOADER_LAYERS_DISABLE=~implicit~`.
