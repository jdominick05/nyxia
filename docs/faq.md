# Frequently Asked Questions (FAQ)

### Can I play Xbox Series X|S games right now?
**No—not yet.** Nyxia is in early active development. Today, the project provides the `.szvd` game storage engine and CLI (`nyxia-pack`), the cross-platform OS abstraction layer (`nyxia-os`), and a verified Vulkan 1.3 compute pipeline (`nyxia-app --smoke`) built on [Gantry](https://github.com/jdominick05/gantry). The `egui` desktop UI, console kernel HLE, and D3D12 graphics bridge are still ahead on the [Roadmap](roadmap.md).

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
- **No extraction needed:** Independent 64–256 KiB Zstd frames allow fast random-access reads directly from the compressed file.
- **Smaller footprints:** Zero-filled blocks take 0 bytes, and identical chunks are automatically deduplicated.
- **Bit-rot protection:** Every chunk and manifest is covered by a **BLAKE3 Merkle tree**, verifiable anytime with `nyxia-pack verify`.
- **Non-destructive updates & mods:** Delta `.szvd` layers store only changed chunks on top of your base image, so a 2 GB patch stays ~2 GB instead of rewriting a 100 GB archive.

Nyxia's virtual filesystem (`TitleVfs`) is also designed to support loose directories and raw image adapters alongside `.szvd`. See [docs/szvd-format.md](szvd-format.md) for the technical specification.

---

### Is Nyxia portable? Does it require an installer?
**Yes—Nyxia is designed to be fully portable.** The goal is a single-binary executable you can drop into any folder (or onto a USB drive / handheld SD card) and run without a system installer or registry clutter.

---

### What hardware and GPUs are supported?
Nyxia requires **Vulkan 1.3**:
- **Tier 1 (Best affinity):** AMD RDNA2 / RDNA3 GPUs (Linux RADV / Windows Adrenalin), which share ISA lineage with Gantry's GFX10.3 shader compiler.
- **Tier 2:** NVIDIA Turing+ and Intel Arc GPUs with Vulkan 1.3 drivers.
- **CPU & Storage:** A modern 64-bit CPU (AVX2 on x86-64, or ARMv8.2+ on supported ARM64 hosts), **16 GB+ RAM**, and an **NVMe SSD** are recommended for streaming modern title assets.

---

### Why is Nyxia licensed under `AGPL-3.0-or-later` while Gantry is `MIT`?
[Gantry](https://github.com/jdominick05/gantry) is a standalone, reusable clean-room GFX10→SPIR-V compiler and Vulkan 1.3 GPU host library, licensed under **MIT** so any graphics or compute project can build on it. **Nyxia** is the end-user emulator built on top of Gantry, licensed under **AGPL-3.0-or-later** so improvements to the emulator itself remain open and shared back with the community. Both repositories maintain a strict clean-room and dependency boundary.

---

### How can I follow progress or help out?
- **Star or Watch** the repository on GitHub to follow milestones and releases.
- **Test & report bugs** with `nyxia-pack` or `nyxia-app --smoke` using the [Bug Report](https://github.com/jdominick05/nyxia/issues/new?template=bug_report.yml) form.
- **Contribute** code, `egui` UI work, documentation, or tests—check [CONTRIBUTING.md](../CONTRIBUTING.md) and [docs/roadmap.md](roadmap.md) to get started.
