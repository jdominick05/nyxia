# Shaders, DXIL, NOBC/FSSM & GFX10 Learnings

Verified against `main` (`crates/nyxia-d3d12`). For pinned `gfx10-spv` IR/root/policy constraints, see [gantry.md](gantry.md#gfx10-spv-ir-roots--policy-gates).

## DXIL Parsing & LLVM 3.7 Bitcode Encodings

- **Fixtures named `*.dxil` are full DXBC containers.** Files under `crates/nyxia-d3d12/tests/fixtures/` contain the full DXBC container (with a `DXIL` chunk inside); parse them via `parse_dxbc_container` and keep new `dxc` fixtures in the same format.
- **PSV system-value encodings.** `dxc`-emitted PSV signatures encode system values numerically with `SV_Position = 1` and `SV_VertexID = 6`. Key builtin selection off those exact numbers or the semantic name, never an assumed `7`/`8` offset.
- **Multi-word `dx.op` returns are structs, not vectors.** `dxc` declares multi-word aggregate returns (e.g. `waveActiveBallot`) as named structs such as `%dx.types.fouri32 = type { i32, i32, i32, i32 }`, never LLVM vectors.
- **Function retention & `RET` records.** DXIL parsing retains defined functions in module order with per-function types/constants; non-`dx.op` helper calls are expanded by a pre-emission IR inliner. Void `RET` carries 0 operands; non-void carries `[type, value]`; a 1-operand `RET` is malformed and rejected.
- **`CST_CODE_WIDE_INTEGER` vs `CST_CODE_INTEGER`.** LLVM 3.7 emits widths `<= 64` via `CST_CODE_INTEGER` and `> 64` via `CST_CODE_WIDE_INTEGER` (sign-rotated 64-bit words, word 0 LSB). `dxil.rs` defensively accepts 1-word `<= 64`-bit wide records and explicitly refuses wider/multi-word ones.
- **Sign-rotated encoding corner case.** Raw value `1` ("-0") means `i64::MIN` at 64 bits, not `0`. `decode_sign_rotated` in `dxil.rs` returns `i64`, so that special case is exact only for 64-bit constants.
- **`CST_CODE_DATA` is raw zero-extended.** Unlike `CST_CODE_INTEGER` (sign-extended via `decode_sign_rotated`), `CST_CODE_DATA` words hold raw element bits (e.g. `i8 -1` arrives as `255`). Widening narrow ints from `LlvmConst::Data` requires explicit width sign-extension (`as u8 as i8`), not masking.
- **`FUNC_CODE_INST_ALLOCA` (LLVM 3.7).** Encodes `[inst_ty, size_ty, size, align]` with an **absolute** `size` value ID (not relative) and the explicit-type flag at bit 6; bit 7 carries no SwiftError meaning in 3.7.
- **`CALL`/`INVOKE` arg decoding (LLVM 3.7).** Fixed parameters are plain relative value IDs, while variadic tail arguments are value-type pairs (explicit type word only on forward refs); the callee is always a pair. Split decoding at the function type's param count.

## DXIL Lowering & Console Intrinsics

- **`i64` stays `uvec2`.** DXIL `i64` values remain `uvec2` (`SpirvScalarTy::U64` packing) with no `Int64`/`Float16` SPIR-V capability emitted; lower 64-bit wave ops and packed-F16 ops from 32-bit words/halves.
- **`ty_carry_struct` is lazily emitted.** In `dxil.rs`, `ensure_carry_struct` (`Cell<Option<u32>>`) declares the `{ u32, u32 }` carry struct on first use rather than tying it solely to root-signature or global-load/store lowering.
- **Buffer load stride scaling.** `dx.op.bufferLoad` handles raw (`DXOP_RAW_BUFFER_LOAD`), `handle_kind == 11`, and structured (`handle_stride > 0`) indexing separately from typed 4-byte loads. Verify stride-sensitive behavior with a `float4`/structured fixture rather than relying only on `uint` stride-4 tests.
- **Four touchpoints for bodyless `xbox.*` intrinsics.** Adding one requires: (1) `classify_callee`, (2) its `validate_*` call, (3) the emit `Call` arm, and (4) the `collect_dxil_ir_audit` inventory exemption. Missing (4) leaves `--scan-dxil` reporting `external_bodyless`.

## NOBC / FSSM Unpacking & GFX10 ISA

- **`XBCH` tail lies outside the declared bitcode slice.** In stripped `NOBC` unpacking, the `XBCH` payload after the sentinel may fall outside the parsed bitcode slice; search the raw DXIL bytes (`has_xbch_tail` / `xbch_candidate_regions`), and keep scanner telemetry and unpacking in agreement.
- **FSSM `code_off` can equal the minimum header size.** Guard header-word diagnostic windows at `code_off` (`FSSM_USER_DATA_HEADER_BYTES = 0x100`), never at a fixed offset past user-data fields, or raw ISA words are logged as header metadata.
- **Unrecognized FSSM preambles fail closed.** A retained unrecognized preamble decodes as unknown opcodes at offset 0 rather than silently mislaunching with a default Y/Z.
- **GFX10 `COMPUTE_PGM_RSRC2` bit layout** (source: Linux `gc_*_sh_mask.h` / LLVM `AMDGPUUsage`):
  - `USER_SGPR` (count = first system SGPR): bits `[5:1]`
  - `TGID_X/Y/Z_EN`: bits `7` / `8` / `9`
  - `TG_SIZE_EN`: bit `10`
  - `TIDIG_COMP_CNT`: bits `[12:11]` (`0/1/2` = 1/2/3 VGPR components)
  - `LDS_SIZE`: bits `[23:15]` × 512 B
- **Hand-assembled GFX10 test word encoding.** In VOP1/VOP2, `src0` encodes SGPRs as `0..255` (`128+` = inline immediates) and VGPRs as `256 + reg`, while VOP2 `vsrc1` is the raw VGPR number. `vop1(op, dst, 2)` moves from `s2`, not `v2`.
- **`wave64` detection in `nobc_fssm.rs`.** `ShaderStage::Vertex`, `ShaderStage::Fragment`, and `ShaderStage::Compute` all run `detect_wave64(&decoded)?` and thread the flag through initial `ir::build` and patched-ISA rebuild.
- **D3D12-to-Vulkan clip-space Y inversion (`VertexOptions { flip_y: true }`).** Gantry `VkHost` (`vk_viewports`) enforces positive Vulkan viewport height (`NDC y = -1` top) and maps D3D12 `FrontFace::Clockwise` directly to `vk::FrontFace::CLOCKWISE`. Xbox D3D12 NOBC/FSSM vertex shaders export Y-up clip-space `pos0`, so `nobc_fssm.rs` must emit with `VertexOptions { flip_y: true }` (emitting `OpFNegate` on `pos0.y` before constructing/storing `gl_Position`) to prevent vertical inversion and inverted-winding backface culling while keeping `SV_Position`, scissor rects, and `dFdy` aligned with D3D12.
- **Two root-layout producers in `nobc_fssm.rs`.** Changes to root-table layouts must audit both `root_block_from_nyrs` and the legacy `user_data` branch of `build_root_layout_and_bindings` (which derives table `range` from `root_dword_offset / 2`).
- **Raw barycentrics fail before `with_raw_barycentrics`.** `derive_stage_inputs` maps barycentric VGPRs only from `v_interp_p1/p2` sources, so a raw `v0`/`v1` read without `v_interp_*` fails as unmapped before `ParamWidths::default().with_raw_barycentrics(true)` applies.
- **FSSM diagnostic dedupers are process-global statics.** Emission/cap tests must spawn the env-gated child runner and count its stderr rather than asserting in-process.

## `ShaderCache` vs `ID3D12ShaderCacheSession`

- **Distinct APIs.** `ShaderCache` lives in `shader_mem_cache.rs` (intentionally outside `TRANSLATOR_FILES` in `build.rs`, re-exported via `crate::shader::...`; translation/dispatch stays hashed in `shader.rs`), persisted via `shader_disk_cache/` (v5 chunked binary format + append-only `.wal`: magic `b"NYXSPVC\0"` / `b"NYXSPVW\0"`, 204-byte header carrying 5 effective per-bucket fingerprints `[raw, nyxs, dxbc, dxil, nobc_fssm]`, 1-byte per-entry bucket tag, zstd level 1, BLAKE3-checksummed, atomic write; v1..=v4 discarded cleanly as `VersionMismatch`). `build.rs` / `build_fingerprint.rs` partition `TRANSLATOR_FILES` into disjoint `SourceBucket`s (`SharedCore` includes `src/shader.rs` and the `gfx10-spv` `Cargo.lock` stanza with fail-closed full-lockfile fallback) so family-only edits drop only affected buckets on load. Compiled SPIR-V payloads in memory are stored in `SpirvWordStore` (`shader_word_store.rs`, also outside `TRANSLATOR_FILES`): modules >= 4 KiB that shrink under level-1 zstd are held compressed (`Arc<[u8]>` + `word_count`); smaller or incompressible modules stay `Raw(Arc<Vec<u32>>)`. Budget checks use `word_count` without decompressing, decompression runs outside `modules`/`in_flight` locks with fail-closed eviction and recompile on corruption, and `ShaderCacheStats` reports `in_memory_compressed_bytes` / `in_memory_uncompressed_bytes` directly from the map. Public `ID3D12ShaderCacheSession` (`shader_cache.rs`, 12 vtable slots) exposes `FindValue`, `StoreValue`, void `SetDeleteOnDestroy`, and dual-convention-sret `GetDesc` (no `OpenValue`/`SetDeleteOnClose`).

## Mesh Output Interface

- **A `PerVertexKHR` fragment input pins its `Location`.** `spirv_mesh_compact` (outside `TRANSLATOR_FILES`) packs a mesh/fragment pair per pipeline when the mesh stage declares more than 32,768 bytes of output. Vulkan counts every custom mesh variable as four scalars per `Location`, used or not. A per-vertex input and the mesh output it reads keep their `Location`, type and all four components, and packed channels take the other numbers. The outer array of a per-vertex input takes no `Location`; any other array, a 16-bit or integer type and an unmatched per-vertex input leave the pair as it is.

## SPIR-V Validation

- **CI does not install `spirv-tools`.** `validate_with_spirv_val` helpers across `dxil_*_tests.rs` invoke `spirv-val` only if present on `PATH`. Tests named "validates" only prove compilation in CI — verify SPIR-V validity with a local `spirv-val` or a Lavapipe E2E run.
- **Disk-loaded `Failed` entries recover exact static labels at load time (#786).** `.spvcache` stores only `(kind, message)`, so `shader_disk_cache.rs::recover_failed_entry` re-parses the pinned `gfx10_spv::ShaderError` `Display` shapes (`not a DXBC container`, `malformed shader: <msg>`, `GFX10 code at 0x<hex>: <reason>` / `... <what> is not supported`; offset discarded) and the bridge-error messages into `static_label` / `gfx10_error` via a capped (512 labels, 256 bytes, no control chars) process-wide interner, falling back to the generic `cached ... error` labels. Keep this loader-side: touching `shader.rs` changes `SHADER_CACHE_TRANSLATOR_FINGERPRINT` and invalidates every existing cache. `classify_shader_bridge_error` returns the exact upstream `&'static str` (never the offset) for `Gfx10Spv`; the Display-shape pin test fails loudly on a Gantry bump that changes the text.
- **The shader input capture must see every input of a cache key.** `NYXIA_SHADER_CAPTURE_DIR` (`shader_capture/`, outside `TRANSLATOR_FILES`) records at `ShaderCache::get_or_compile_with_translator`. A new `ShaderCompileOptions` field stops `shader_capture/record.rs::encode_options` from compiling (exhaustive destructure); a new input that bypasses options (an environment variable or global read by the translator) must be added to the input record by hand, or an offline translation silently differs from the live one. `nyxia-app --rebuild-shader-cache` replays the captured requests through the same `ShaderCache` call and writer, so a test can compare its file with a live one. See `designs/offline-shader-rebuild-plan.md`.
