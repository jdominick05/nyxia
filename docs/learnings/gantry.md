# Pinned Gantry & `gfx10-spv` Learnings

Verified against pinned Gantry rev `5752b97994bd777df643208140ddfb5eee2655e4` (`Cargo.toml`/`Cargo.lock`). Re-verify entries whenever bumping the Gantry pin.

## Inspecting & Updating the Pin

- **Gantry is not vendored here.** Run `cargo fetch --locked` first, then inspect `~/.cargo/git/checkouts/gantry-*/<rev>/`. To scope a bump, run `git log` / `git diff --stat <old>..<new>` inside the bare `~/.cargo/git/db/gantry-*/` repo — a targeted pin can silently carry unrelated `gfx10-spv` commits.
- **Verify a pin against a release tag.** Annotated tags require dereferencing: `git ls-remote --tags https://github.com/jdominick05/gantry` and compare the `^{}` commit to `rev` in `Cargo.toml`/`Cargo.lock`. Note that `5752b97994bd777df643208140ddfb5eee2655e4` sits ahead of `v0.1.0-alpha.2` (`d5e25580b0890fc720be26cd176360cddfbd6ab0`).
- **Missing upstream symbols locally.** `gfx10-spv` root-binding types (`SgprBinding`, `HeapBinding`, `TableLo`/`TableHi`/`TablePtr32`) live in `~/.cargo/git/checkouts/gantry-*/<rev>/crates/gfx10-spv/src/spirv/root.rs`. A repo-wide grep in Nyxia will not find them.

## `Context`, Validation & `Features`

- **Missing validation layer fails silently.** `gantry_host::context::Context::new(validation=true, ...)` prints a notice and creates the instance without `VK_LAYER_KHRONOS_validation` if absent, leaving validation error counts at zero. `Context` exposes no validation-enabled flag, so re-enumerate `context.entry` to confirm the layer is active.
- **48-bit BDA limit.** `"buffer address above 48 bits"` originates in Gantry (GFX10 `V#` base is 48 bits). It refuses root, heap, and typed-view addresses `>= 1 << 48` rather than truncating.
- **Sampler anisotropy normalization.** `VkHost` has no enable/disable flag — it enables Vulkan anisotropy purely from `max_anisotropy > 1` and rejects the sampler if unsupported. Normalize `max_anisotropy` to `1` for non-anisotropic D3D12 filters.
- **`Features::max_root_constants_dwords` is host-derived.** `VkHost` reports `min(max_push_constants_size / 4, 64)` (32 on min-conformance devices), `MockHost` reports `64`, and `Features::minimal()` reports `16`. Gate against the live host value, not D3D12's 64-dword ceiling.
- **RFC 0025 ops are feature-gated.** `resolve_texture`, `fill_buffer`, and `clear_color_texture` require `Features::transfer_clears_and_resolve`; keep staging/skip fallbacks when false.
- **WSI `SurfaceTarget` has no Linux variant.** It provides `Win32` and `Metal` (`CAMetalLayer`). `VkHost` requires `Context::new(..., Some(window))` or `single_plane_swapchain` stays `false` and swapchain calls return `Unsupported`.
- **`GpuError` allocation-free formatting.** Reasons are `&'static str`; `message()` returns the bare reason without category prefix (unlike `Display`), ideal for untraced diagnostic paths.
- **Forwarding wrappers cannot clone-and-drop `Arc<dyn HostGpu>` per call.** `features()`/`adapter_info()` return `&self` refs and `map_buffer` returns `MappedRange<'_>`. Cache owned `Features`/`AdapterInfo` and gate shutdown on outstanding mappings (`SessionHostGpu`).

## Retirement & Queue Ordering

- **Buffers are NOT timeline-retired by `VkHost`.** `destroy_buffer` frees immediately, and the trait contract puts completion waiting on the caller. Never destroy a host buffer referenced by a submitted recording directly from `Reset`/`Drop` — timeline-retire it first.
- **Command lists ARE timeline-retired by `VkHost`.** `destroy_command_list` defers freeing payloads until the last submission completes, and `begin` reuses a completed list's pool or allocates a fresh pool and retires the old one if still in flight. Submitted lists do not need a Nyxia-side `wait_idle` before destroy or re-begin.
- **Single-queue serialization in `VkHost`.** Every command-list kind (including `CommandListKind::Copy`) submits on one queue under one lock in call order. Do not rely on that ordering generically — the `HostGpu` trait itself does not guarantee it.

## `VkHost` vs `MockHost`, Formats & Pipelines

- **`MockHost` gaps.** `MockHost` does not override `buffer_memory_requirements`, `texture_memory_requirements` (returns `Unsupported("placed resources")`), or `create_graphics_pipeline_ex` (returns `Unsupported("subgroup size")`). Use a custom stub host when testing host-requirements or subgroup-size paths.
- **Depth-color copies & `Format::texel_size`.** `MockHost::copy_texture` rejects depth↔color copies; pinned `VkHost` allows only equal-width `D16↔R16*` and `D32↔R32*` bit-preserving copies via staging buffer. `Format::texel_size(aspect)` gives Depth = 2 B (`D16Unorm`) or 4 B (`D24UnormS8Uint`/`D32Float`/`D32FloatS8Uint`), Stencil = 1 B on combined formats, Color/`DepthStencil` = full `bytes_per_pixel`.
- **Depth-stencil initial states & `sampled` usage.** `VkHost` `texture_state` allows `ShaderResource` on depth-stencil textures only when `usage.sampled` is set, and picks `DepthReadSampled` vs `DepthRead` for `DepthStencilRead` based on `sampled`. `check_format_usage` requires the `SAMPLED_IMAGE` format feature whenever `sampled` is set.
- **Root-table declaration vs bind.** `VkHost` `table()` rejects binds whose range count or counts differ from the declared signature, and `root_layout_of` allocates 2 push dwords per declared range (`vkhost/roots.rs`). Keep declared ranges and binds in lockstep.
- **Graphics subgroup sizes.** `GraphicsPipelineDesc` has no subgroup-size field; use `GraphicsPipelineDescEx` (`create_graphics_pipeline_ex`, already forwarded by `SessionHostGpu`). Compute carries subgroup size directly on its desc.
- **`VkPipelineCache` & `pipeline_metrics` are concrete-type only.** `VkHost::with_pipeline_cache`, `pipeline_cache_data`, and `pipeline_metrics` (`PipelineMetricsSnapshot`) are not on `HostGpu`, so `nyxia-app` retains an `Arc<VkHost>` past `SessionHostGpu` shutdown to seed/save cache bytes. `with_pipeline_cache` validates header vendor/device/UUID and swallows seeded-create errors (falling back to empty); `pipeline_cache_data` skips locking/idle-wait because the cache lacks `EXTERNALLY_SYNCHRONIZED`. `VkHost` also maintains bounded caches for `Module::scan` metadata and lease-guarded `VkShaderModule` handles (bypassing the cache for oversize modules or when leased entries fill the budget).

## `gfx10-spv` IR, Roots & Policy Gates

- **`ir::Program` echoes inputs.** It has no exports field and echoes the `wave64`/`vgprs` passed to `build`. Scan `exp*` instructions in `blocks` for exports. In VS/PS root emission, exports come from `exp` and interps from `vintrp`, so empty `Io.exports`/`Io.interps` is fine (`Io.exports` feeds mesh/legacy paths).
- **Register-read audits must mirror `ir::effects()`.** RMW destinations and indexed/implicit reads go beyond `Fields` `src` lists. `ParamWidths::default()` leaves the undefined-input gate off, so missed reads become `OpUndef` rather than errors. Entry SGPRs become defined only via bindings matching `program.inputs`; dropping boundable SGPR reads triggers `"operand is not defined"`.
- **f16 `v_interp_*` decoding.** f32 `v_interp_*` decode as `Fields::Vintrp`, but `v_interp_p1ll_f16` / `v_interp_p1lv_f16` / `v_interp_p2_f16` decode as `Fields::Valu`. Match by opcode name, not `Vintrp` alone.
- **`unspill` breaks `words.len() == 1` assumptions.** `ir::build`'s `unspill` (`ir.rs`) rewrites parked `v_writelane_b32`/`v_readlane_b32` in place as single-word `s_mov_b32` at the original 8-byte VALU offset. Cross-check source encoding before byte-patching by offset.
- **`RootShape::Table(n)` counts ranges, not descriptors.** It allocates 2 root dwords per range (`ranges.len()`). `TableLo`/`TableHi`/`TablePtr32` `range` selects that range's own `uvec2` root member; with empty `readonly_resources`, no `TableRange` tagging is emitted so a `range: 0` binding can address later ranges of a contiguous same-heap-family table via BDA+offset.
- **`s_swappc_b64` and `s_setpc_b64`.** `gfx10-spv` treats `s_swappc_b64` as fall-through in IR (`Flow::Next`) and rejects it at emit — Nyxia must elide it before emit (e.g. vertex fetch-shader prolog patching in `nobc_fssm.rs`). Resolved far-jump and jump-table `s_setpc_b64` are lowered out of IR `insts` (flow moves to block exit), so scans over `inst.reads` see only unresolved `s_setpc_b64`.
- **Policy-gated refusals.** Masked-sample refusals come in two strings: `"masked image sample"` (initial gate) and `"masked image sample helper lane"` (coordinate-faithfulness check in `image.rs`). Any Strict-to-Approximate retry must match both. Audit policy gates by each site's own guard (`Strict`/`!approx_helper`), not nearby policy comments (`"image descriptor"`, `"permlane operand"` are false positives).
- **`ShaderError` Display safety.** Payloads contain only `&'static str` literals, numeric offsets, and mnemonic names — never formatted user data — so logging needs only whitespace/path sanitization.
