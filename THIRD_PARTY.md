# Third-Party Components and Provenance

Nyxia is licensed under the **GNU Affero General Public License v3.0 or later** (`AGPL-3.0-or-later`, see [LICENSE](LICENSE)).

## Original Source

All code in `crates/nyxia-vfs`, `crates/nyxia-pack`, `crates/nyxia-os`, `crates/nyxia-hle`, `crates/nyxia-d3d12`, and `crates/nyxia-app`, together with `docs/szvd-format.md`, is original clean-room work licensed under `AGPL-3.0-or-later`. No source code, structs, shaders, or test fixtures were copied from external emulators or private runtimes.

## Upstream GPU Runtime Dependency (MIT)

| Crate | Source | Revision | License | Scope |
|---|---|---|---|---|
| `gfx10-spv` | `https://github.com/jdominick05/gantry` | `8c66045a4327` | MIT | GFX10.3 machine code to SPIR-V 1.6 compiler (`nyxia-d3d12`, `nyxia-app`) |
| `gantry-host-api` | `https://github.com/jdominick05/gantry` | `8c66045a4327` | MIT | Neutral `HostGpu` trait surface (`nyxia-d3d12`, `nyxia-app`) |
| `gantry-host` | `https://github.com/jdominick05/gantry` | `8c66045a4327` | MIT | Vulkan 1.3 `VkHost` implementation (`nyxia-app`, `nyxia-d3d12` dev-dependencies) |

## Tooling

### `tools/privacy_scan.py` & `tools/visual_check.py` — MIT

Adapted from Gantry (`tools/privacy_scan.py` and `tools/visual_check.py`, MIT License) to enforce clean-room/secret/path hygiene and deterministic RGBA PNG visual regression checks.

## Direct Crate Dependencies

| Crate | Manifest | License | Used By |
|---|---|---|---|
| `anyhow` | `1` | MIT OR Apache-2.0 | `nyxia-pack`, `nyxia-app` |
| `arboard` | `3` | MIT OR Apache-2.0 | `nyxia-app` (`default-features = false`, clipboard context-menu support) |
| `blake3` | `1` | CC0-1.0 OR Apache-2.0 OR Apache-2.0 WITH LLVM-exception | `nyxia-vfs`, `nyxia-d3d12`, `nyxia-app` |
| `clap` | `4` | MIT OR Apache-2.0 | `nyxia-pack`, `nyxia-app` |
| `eframe` | `0.38` | MIT OR Apache-2.0 | `nyxia-app` (`clipboard` + `glow` + `default_fonts` + `x11` + `wayland`, `default-features = false`) |
| `egui` | `0.38` | MIT OR Apache-2.0 | `nyxia-app` (`default_fonts`, `default-features = false`) |
| `flate2` | `1` | MIT OR Apache-2.0 | `nyxia-d3d12`, `nyxia-hle` (`default-features = false`, `zlib-rs` pure-Rust SIMD-accelerated zlib backend for `XBCH` and DirectStorage zlib unpacking) |
| `image` | `0.25` | MIT OR Apache-2.0 | `nyxia-app` (`png`, `jpeg`, `webp`, `default-features = false`) |
| `libc` | `0.2` | MIT OR Apache-2.0 | `nyxia-os` (`cfg(unix)`) |
| `rfd` | `0.15` | MIT OR Apache-2.0 | `nyxia-app` (`xdg-portal`, `async-std`, `default-features = false`) |
| `serde` | `1` | MIT OR Apache-2.0 | `nyxia-app` |
| `serde_json` | `1` | MIT OR Apache-2.0 | `nyxia-app` |
| `thiserror` | `2` | MIT OR Apache-2.0 | `nyxia-vfs`, `nyxia-os`, `nyxia-hle`, `nyxia-d3d12` |
| `ureq` | `3` | MIT OR Apache-2.0 | `nyxia-app` (`rustls`, `json`, `default-features = false`) |
| `windows-sys` | `0.61` | MIT OR Apache-2.0 | `nyxia-os` (`cfg(windows)`) |
| `zstd` | `0.13` | MIT | `nyxia-vfs`, `nyxia-d3d12` |

## Data & Test Assets

No title files, firmware, shader dumps, or GPU captures exist in this repository. All test inputs are synthetic byte patterns, and the smoke compute shader in `nyxia-app` is hand-assembled from public AMD RDNA2 ISA documentation.

## Hardware Addressing Specifications Referenced

- AMD GFX10/RDNA2 non-XOR texture swizzle patterns and reverse-mip / packed mip-tail layout formulas in `crates/nyxia-d3d12/src/resource/gfx10_swizzle/` are clean-room Rust reimplementations derived from the public MIT-licensed AMD PAL `addrlib` specification (no third-party source files are copied or vendored).
- BCPack MDU rANS entropy decoding, static parametric probability models, deterministic multi-lane read scheduling, and runtime-table-backed `BC1`, `BC3`, `BC4`, `BC5`, `BC6H`, and `BC7` block reconstruction in `crates/nyxia-hle/src/bcpack/` are clean-room Rust implementations derived solely from public specifications: US Patent `US11234023B2`, Microsoft's MIT-licensed `microsoft/silicon-rans` (`mdu_minirans.v`, revision `2f6827d8a4e6a78029c372f20d8b61f7cd408fc5`), the public MIT-licensed `Tim0219800/bcpack-decoder` bitstream specification (`docs/SPEC.md`, revision `d2cb8f345f628b6dd28f9af31cd9070f80f178b3`), the public MIT/Apache-2.0 `Ahmet-Dedeler/bcpack-rs` specification (`docs/BCPACK_SPEC.md`, `docs/findings/bc345-bc7.md`, and `docs/findings/bc6h.md`, revision `95da8ca0e27cba836b1d87df919f654d7476692a`), and Microsoft's public Direct3D 11 `BC6H`/`BC7` format specifications. No third-party source files or learned constant tables are copied or vendored.
