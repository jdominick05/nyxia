# Frequently Asked Questions (FAQ)

### Can I play Xbox Series X|S games right now?
**Partially—Nyxia is in active Pre-Alpha (`v0.1.0-alpha.7+`).** Nyxia now boots an unmodified commercial Xbox Series X|S title on real Vulkan 1.3 hardware through its sign-in prompt, 4K video playback, interactive setup/menu UI, live controller/keyboard input, and initial level/asset streaming—alongside the `egui` desktop shell, `.szvd` game storage toolkit (`nyxia-pack`), 10-page `nyxia-bench.szvd` GPU benchmark, and full offline GDK/D3D12.X runtime. Full 3D world initialization and playable gameplay across multiple titles are still ahead (`v0.1.0-alpha.8` and later; see the [Roadmap](roadmap.md) and [Compatibility Status](compatibility.md)).

---

### Which consoles does Nyxia target?
Nyxia targets the **Xbox Series X and Xbox Series S (9th-generation / Gen9)** console architecture, built from scratch as an independent clean-room project (with zero code derived from other emulators).

---

### Where do I get games, firmware, BIOS, or keys?
**From your own legally owned console and discs/purchases.** Nyxia does **not** include, link to, or distribute games, firmware, encryption keys, or BIOS files, and contains no DRM-bypass or decryption tools. Requests for copyrighted files or piracy instructions will be closed immediately.

---

### Why does Nyxia use `.szvd` instead of loose folders or raw disk images?
Modern Gen9 games routinely span **50–150+ GB** across thousands of files. Extracting or duplicating those folders wastes huge amounts of SSD space and makes backing up or patching painful.

**`.szvd` (Seekable Zstd Virtual Disk)** solves that much like `.rvz` in Dolphin or `.chd` in MAME:
- **No extraction needed:** Independent 64–256 KiB Zstd frames allow fast random-access reads directly from the compressed file, backed by a bounded **`384 MiB`** per-reader chunk cache (tunable via `NYXIA_VFS_CHUNK_CACHE_MB`).
- **Smaller footprints:** Zero-filled blocks take 0 bytes, and identical chunks are automatically deduplicated.
- **Bit-rot protection:** Every chunk and manifest is covered by a **BLAKE3 Merkle tree**, verifiable anytime with `nyxia-pack verify`.
- **Non-destructive updates & mods:** Delta `.szvd` layers store only changed chunks on top of your base image, so a 2 GB patch stays ~2 GB instead of rewriting a 100 GB archive.

Nyxia's virtual filesystem (`TitleVfs`) also supports loose directories and raw image adapter traits alongside `.szvd`. See [docs/szvd-format.md](szvd-format.md) for the technical specification.

---

### How do I manage the shader/pipeline cache or offline user profile?
Open **Settings** inside `nyxia-app`:
- **Shader & Pipeline Cache:** Toggle persistence on or off, inspect disk usage for both the compiled SPIR-V cache (`.spvcache` v3) and Vulkan `VkPipelineCache`, or clear them when no guest session is active. During live sessions, Nyxia automatically checkpoints `.spvcache` every 30 seconds and saves both caches on shutdown. The `VkPipelineCache` is also saved during the session once 10 seconds of new driver compile time have gathered, at most every 2 minutes, so a killed process keeps most of it.
- **Keeping `VkPipelineCache` warm across builds (Windows AMD):** AMD's Windows Vulkan driver hashes the case-sensitive executable basename into every `VkPipelineCache` entry key. Always keep the executable named exact lowercase `nyxia-app.exe`—if you archive multiple builds side-by-side, place each build in its own subdirectory (for example `builds/<tag>/nyxia-app.exe`) instead of renaming the `.exe` file, which would cause 0% cross-run hits and duplicate cache bloat.
- **Console Model (`Settings -> Graphics & GPU`):** Choose whether titles are told they are running on **Xbox Series X** (default) or **Xbox Series S**. The choice is saved as `console_model` in `nyxia-config.json` and applied at the next start of a title; `NYXIA_CONSOLE_MODEL` (`s` or `x`) takes precedence for test runs. It updates `XSystemGetDeviceType`, `XSystemGetAnalyticsInfo` (`form`), `GlobalMemoryStatusEx`, `XMemGetWorkingSetStatistics` and the registry value that a Series S has together (processor counts stay unchanged).
- **User Profile:** Customize the offline local gamertag (default `Nyxia User`) and synthetic XUID served to titles via `XUser`.
- **Controls & Input Mapping:** Configure title-neutral keyboard-to-gamepad bindings (alongside automatic XInput / live `IGameInput` controller support).

---

### What hotkeys are available in the pop-out game window?
- **`Shift+Tab`** — Toggle the translucent in-game overlay (always releases mouse capture).
- **`F3`** — Cycle the performance HUD (`Off`, `Minimal`, `Detailed`, `Developer`).
- **`F11` / `Alt+Enter`** — Toggle borderless fullscreen.
- **`F12`** — Capture a native-resolution PNG screenshot to portable `screenshots/`.
- **`Ctrl+Alt`** *(configurable)* — Release mouse capture while gameplay is focused.

---

### Is Nyxia portable? Does it require an installer?
**Yes—Nyxia is designed to be fully portable.** Portable releases ship as a standalone archive you can extract into any folder (or onto a USB drive / handheld SD card) and run without a system installer or registry clutter. Configuration lives in `nyxia-config.json` right beside the executable.

---

### What hardware and GPUs are supported?
Nyxia requires **Vulkan 1.3**:
- **Tier 1 (Best affinity):** AMD RDNA2 / RDNA3 / RDNA4 GPUs (Linux RADV / Windows Adrenalin), which share ISA lineage with Gantry's GFX10.3 shader compiler.
- **Tier 2:** NVIDIA Turing+ and Intel Arc GPUs with Vulkan 1.3 drivers.
- **CPU & Storage:** A modern 64-bit CPU (AVX2 on x86-64, or ARMv8.2+ on supported ARM64 hosts), **16 GB+ RAM**, and an **NVMe SSD** are recommended for streaming modern title assets.

---

### Why is Nyxia licensed under `AGPL-3.0-or-later` while Gantry is `MIT`?
[Gantry](https://github.com/jdominick05/gantry) is a standalone, reusable clean-room GFX10→SPIR-V compiler and Vulkan 1.3 GPU host library, licensed under **MIT** so any graphics or compute project can build on it. **Nyxia** is the end-user emulator built on top of Gantry, licensed under **AGPL-3.0-or-later** so improvements to the emulator itself remain open and shared back with the community. Both repositories maintain a strict clean-room and dependency boundary.

---

### How can I follow progress or help out?
- **Star or Watch** the repository on GitHub to follow milestones and releases (latest: [`v0.1.0-alpha.7`](https://github.com/jdominick05/nyxia/releases/tag/v0.1.0-alpha.7)).
- **Submit a GPU hardware report** by running **Nyxia Capability Bench** (`nyxia-app --bench --page all --validation --json-report report.json`).
- **Test & report bugs** using the [Bug Report](https://github.com/jdominick05/nyxia/issues/new?template=bug_report.yml) form (never include game files, title names, keys, firmware, or private paths).
- **Contribute** code, `egui` UI work, documentation, or tests—check [CONTRIBUTING.md](../CONTRIBUTING.md) and [docs/roadmap.md](roadmap.md) to get started.
