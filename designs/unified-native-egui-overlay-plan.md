# Unified Zero-Readback Native Vulkan `egui` Overlay Plan (`#1166`)

## 1. Objective & Phased Rollout

Replace the dual in-game overlay architecture (`crates/nyxia-app/src/native_overlay.rs` 5×8 bitmap
rasterizer + host `eframe` readback fallback) with a single **zero-readback native Vulkan `egui`
indexed-mesh + RGBA8 atlas compositor** inside `NativeSwapchainPresenter`, dropping the 5×8
pixel-art look and superseding `#1080`.

To keep each slice reviewable, testable under `VK_LAYER_KHRONOS_validation` on `linux-lavapipe`
and `windows-visual`, and safe against regressions, the work lands in two phases:

1. **Phase 1 (this PR — `nyxia-d3d12` + design plan):**
   - Isolate `NativeSwapchainPresenter` GPU present timestamps (`write_timestamp(first_query + 1)`
     + `resolve_queries`) strictly after guest copy/blit work and before overlay uploads,
     retained-frame copies, and overlay draws on both `record_direct_copy` and `record_blit`.
   - Add the framework-neutral indexed-mesh + RGBA8 atlas compositor to
     `nyxia-d3d12::native_present` (zero `egui` dependency), keeping the existing
     `NativeOverlayLayer` subrect path intact until Phase 2 switches `nyxia-app` over.
   - Prove timestamp placement, dirty-generation zero-upload steady state, sub-region atlas
     patching, fence-tracked retirement, and live Vulkan (`VkHost` / Lavapipe) premultiplied
     pixel-parity with `0` validation errors.
2. **Phase 2 (follow-up PR — `nyxia-app` integration + deletion of legacy 5×8 path):**
   - Drive a dedicated `egui::Context` overlay host in `nyxia-app` (`F3` HUD, compilation pill
     with 3 s stall feedback, corner toasts, and interactive `Shift+Tab`), clone viewport
     `RawInput`, forward `PlatformOutput` (cursor icon, clipboard), translate `TexturesDelta` +
     `ClippedPrimitive::Mesh` into `nyxia-d3d12` neutral commands, and stage non-blockingly.
   - Update `evaluate_native_present_gate` in `crates/nyxia-app/src/native_surface.rs` so
     `overlay_open`, `toast_active`, `perf_hud_visible`, and `compilation_indicator_active` all
     remain on `ActiveGpuOverlay` (`show_native_surface = true`, `hold_readback_guard = false`)
     whenever the native overlay compositor is ready.
   - Keep `represent_last_frame()` active during stalled guest `Present` for compilation pill,
     `Shift+Tab`, and toasts while keeping `F12` screenshots clean (guest frame only).
   - Delete `crates/nyxia-app/src/native_overlay.rs` (~2,350 LOC) and remove the obsolete
     `NativeOverlayLayer` subrect blit code in `crates/nyxia-d3d12/src/native_present/overlay.rs`.

## 2. File-Touch Matrix

### Phase 1 (`nyxia-d3d12` + plan)
| File | Role |
|---|---|
| `designs/unified-native-egui-overlay-plan.md` | Architecture plan, ABI specification, invariants, soundness checklist |
| `crates/nyxia-d3d12/src/native_present/shaders.rs` | Clean-room SPIR-V 1.6 `overlay_mesh_vertex_spirv` and `overlay_mesh_fragment_spirv` |
| `crates/nyxia-d3d12/src/native_present/mesh_overlay.rs` | Neutral `OverlayVertex`, `OverlayTextureId`, `OverlayAtlasUpdate`, `OverlayMeshDraw`, `OverlayMeshFrame`, and `OverlayMeshCompositorState` |
| `crates/nyxia-d3d12/src/native_present/mod.rs` | Export neutral mesh overlay types, hold mesh compositor state + FIFO atlas queue + mesh snapshot on `NativeSwapchainPresenter` |
| `crates/nyxia-d3d12/src/native_present/present.rs` | End `ts_slot` before overlay/retained work on `record_direct_copy` and `record_blit`; prepare, record, commit, and discard mesh overlays (including `represent_last_frame`) |
| `crates/nyxia-d3d12/src/lib.rs` | Re-export `OverlayAtlasUpdate`, `OverlayMeshDraw`, `OverlayMeshFrame`, `OverlayTextureId`, `OverlayVertex` |
| `crates/nyxia-d3d12/src/native_present/tests/` | Mock call-order tests (timestamp isolation, zero steady-state uploads, sub-rect updates, fence retirement, error fallback) + live `VkHost` premultiplied blend pixel-parity test |

### Phase 2 (`nyxia-app` + legacy removal)
| File | Role |
|---|---|
| `crates/nyxia-app/src/unified_overlay.rs` (new) | Dedicated `egui::Context` overlay host, `RawInput` cloning, `PlatformOutput` forwarding, `TexturesDelta` + `ClippedPrimitive::Mesh` translation, dirty-only cadence |
| `crates/nyxia-app/src/game_window/frame.rs` & `crates/nyxia-app/src/runtime/launch.rs` | Stage unified mesh/atlas frames on `ActiveGpuOverlay`, suppress duplicate `eframe` drawing when native surface is visible, extend stalled-Present `represent_last_frame()` trigger |
| `crates/nyxia-app/src/native_surface.rs` | Keep `overlay_open`, `toast_active`, `perf_hud_visible`, and `compilation_indicator_active` on `ActiveGpuOverlay` when `native_overlay_compositor_ready` is true |
| `crates/nyxia-app/src/overlay.rs` & `crates/nyxia-app/src/perf_hud.rs` | Single-source `egui` widgets (rounded cards + 3 s warm-amber compilation stall feedback) shared by native and fallback paths |
| `crates/nyxia-app/src/native_overlay.rs` | Delete (~2,350 LOC) |
| `crates/nyxia-d3d12/src/native_present/overlay.rs` | Delete obsolete software subrect blit path once `nyxia-app` has zero callers |

## 3. Neutral Compositor ABI & Color-Space Contract

### 3.1 Vertex Format (`OverlayVertex`, `#[repr(C)]`, 20 bytes)
| Location | Offset | `VertexFormat` | Semantics |
|---:|---:|---|---|
| `0` | `0` | `Float32x2` | Position in logical UI points `(0, 0)` top-left to `(screen_w, screen_h)` bottom-right |
| `1` | `8` | `Float32x2` | Normalized atlas UV `[0, 1]^2` |
| `2` | `16` | `Unorm8x4` | Premultiplied sRGBA8 vertex color (matches `epaint::Vertex::color`) |

Indices are packed `u32` (`IndexFormat::Uint32`, `PrimitiveTopology::TriangleList`).

### 3.2 Root Signature & Push-Constant Layout (`VkHost` ABI)
- Parameter `0`: `RootParameter::Constants { shader_register: 0, register_space: 0, dword_count: 4 }` -> byte offsets `0..16` (declared as 4 scalar `u32` members matching Gantry `RootLayout::members()`):
  - `offset 0` (`u32`, bitcast to `f32`): `scale_x = 2.0 / screen_w_pts`
  - `offset 4` (`u32`, bitcast to `f32`): `scale_y = 2.0 / screen_h_pts`
  - `offset 8` (`u32`): `flags = 0`
  - `offset 12` (`u32`): `reserved = 0`
- Parameter `1`: `RootParameter::Table { shader_register: 0, register_space: 0, ranges: &[SRV(1)] }` -> byte offsets `16..24` (`uvec2 srv_table_addr`)
- Static sampler `s0` (`Filter::Linear`, `mip_filter: Nearest`, `AddressMode::Clamp`) -> byte offsets `24..32` (`uvec2 sampler_table_addr`)

Total push-constant block size: `32` bytes (`8` dwords), matching Gantry `vkhost/roots.rs` placement rules exactly.

Vertex NDC transform:
```text
ndc_x = pos.x * scale_x - 1.0
ndc_y = pos.y * scale_y - 1.0
gl_Position = vec4(ndc_x, ndc_y, 0.0, 1.0)
```
With Vulkan top-left origin (`OriginUpperLeft`), `(0, 0)` maps to `(-1, -1)` (top-left) and
`(screen_w, screen_h)` maps to `(+1, +1)` (bottom-right).

### 3.3 Premultiplied Alpha & UNORM/sRGB Math
`egui` emits premultiplied sRGBA8 vertex colors and premultiplied sRGBA8 atlas textures:
- Atlas textures are created as `Format::R8G8B8A8Unorm` (no hardware sRGB decode).
- Fragment shader computes gamma-space product `out = v_color * tex_sample`.
- Blend state on the overlay pipeline is premultiplied over:
  ```rust
  BlendState::separate(
      BlendFactor::One,
      BlendFactor::OneMinusSrcAlpha,
      BlendOp::Add,
      BlendFactor::One,
      BlendFactor::OneMinusSrcAlpha,
      BlendOp::Add,
  )
  ```
  - On `Format::B8G8R8A8Unorm` (`PREFERRED_FORMAT`): `dst_out = src + dst * (1 - src.a)` in sRGB-encoded space, matching `egui_glow` and `headless_png.rs` bit-for-bit without dark halos around antialiased glyphs.
  - On sRGB swapchains (`dst_format.is_srgb()`): `OverlayMeshCompositorState::create_pipeline` fails closed with `GpuError::Unsupported("srgb overlay target")` so `overlay_mesh_compositor_ready` drops to `false` and falls back to `eframe` rather than applying an inaccurate linear premultiply.

## 4. Dedicated `egui::Context` Lifecycle (Phase 2 Design)

Because `eframe` owns tessellation and painting of the main viewport pass, the native overlay
uses a dedicated `egui::Context` owned by the launch window (mirroring `headless_png.rs`):

1. **Theme & fonts**: initialized once with `theme::apply_nyxia_theme(&overlay_ctx, palette, true)` and updated whenever `ThemeId` changes.
2. **Input cloning**: each viewport tick while `gate.show_native_surface` is true (and an overlay is visible or `Shift+Tab` is open):
   - Windows `NativePresentationSurface` already returns `HTTRANSPARENT` on `WM_NCHITTEST`, so pointer, wheel, focus, and keyboard events arrive on the parent `eframe` viewport.
   - Clone `screen_rect` (logical points), `pixels_per_point`, `time`, `focused`, `modifiers`, and `events` from `vp_ctx.input(...)` into a fresh `egui::RawInput` for `overlay_ctx`.
   - When `Shift+Tab` is closed (non-interactive HUD/pill/toast only), omit pointer/keyboard events so the dedicated context never steals focus or repaints on mouse motion, and gate ticks on a dirty/cadence check (100 ms HUD, 50 ms animated pill, immediate on toast/state change).
3. **Output forwarding & fail-closed primitive handling**:
   - Run `overlay_ctx.run_pass(raw_input, |ctx| { ... })` invoking the exact same `render_perf_hud`, `render_compilation_pill`, `render_toast`, and `render_in_game_overlay` widgets.
   - Forward `full_output.platform_output.cursor_icon` to `vp_ctx.set_cursor_icon(...)` when `Shift+Tab` is open, and forward clipboard copy commands (`OutputCommand::CopyText`) via `vp_ctx.copy_text(...)` / `arboard`.
   - Convert `full_output.textures_delta` into `Vec<OverlayAtlasUpdate>` and enqueue FIFO via `NativeSwapchainPresenter::enqueue_overlay_atlas_updates` (never overwrite deltas, so multi-UI-tick bursts before one guest `Present` never lose font atlas creations or sub-rect glyph patches).
   - Tessellate `full_output.shapes` at `pixels_per_point` and convert `ClippedPrimitive::Mesh` into `OverlayMeshFrame` (vertices, indices, clamped physical-pixel scissors). Any non-`Mesh` `ClippedPrimitive` (e.g., `Primitive::Callback`) fails closed by skipping the unsupported primitive cleanly without panicking.
   - Suppress painting those overlays on `vp_ctx` while `gate.show_native_surface` is true so `eframe` never double-renders behind the child `HWND`.

## 5. Metrics Isolation & Resource Retirement Invariants

1. **Timestamp isolation (`present.rs`)**:
   - `record_direct_copy`: `write_timestamp(first_query + 1)` + `ts.readback_buf` barrier + `resolve_queries` run immediately after the guest `copy_texture(src -> dst)`, strictly before any retained-frame copy, overlay upload, or overlay render pass.
   - `record_blit`: the guest `LoadOp::Clear` render pass always ends before `write_timestamp(first_query + 1)` + `resolve_queries`; retained-frame copy and overlay uploads/draws execute afterward in a `LoadOp::Load` pass (with a `GlobalBarrier` `RENDER_TARGET_WRITE -> RENDER_TARGET_READ | RENDER_TARGET_WRITE` when `retained` is `None` and `host.features().global_barriers` is true so consecutive dynamic render passes have zero Vulkan synchronization hazards).
   - `represent_last_frame()` passes `ts_slot = None` and never records guest frame timestamps.
2. **Dirty-only GPU uploads & zero steady-state `wait_idle()`**:
   - Unchanged `OverlayMeshFrame::generation` with an empty atlas queue performs zero `map_buffer`, zero `copy_buffer_to_texture`, and zero buffer allocations.
   - Geometry buffers (`MemoryClass::Upload`, `BufferUsage { vertex: true, index: true }`) are immutable per uploaded generation: dirty frames write into an idle recycled buffer (or grow-only allocation) and retire the previous buffer behind `in_flight_fences`, recycling it back into the pool once its fences complete.
   - Atlas textures use an SRV heap (`64` slots) with fence-tracked `RetiredOverlayResource` destruction on `SetFull` replacement and `Free`; atlas upload staging uses per-ring-slot grow-only `MemoryClass::Upload` buffers (`copy_source: true`).
3. **Fail-closed error isolation**:
   - Any atlas/geometry prepare or recording error raises `RecordError::Overlay`, clears `overlay_compositor_ready` to `false`, resets the command list, and retries the guest-only presentation so guest rendering never breaks.
   - On `Drop`, `NativeSwapchainPresenter` waits idle and destroys every atlas texture, view, geometry buffer, staging buffer, pipeline, root signature, and descriptor heap (asserted to return to `0` live handles in unit tests).

## 6. Soundness Checklist

- [x] `nyxia-d3d12` adds zero `egui` / `epaint` dependencies.
- [x] Root signature push-constant layout (`32` bytes: `Constants(4)` + `Table(1)` + `StaticSampler(1)`) matches Gantry `vkhost/roots.rs`.
- [x] Premultiplied blend (`One`, `OneMinusSrcAlpha`, `Add` for both RGB and alpha) matches `egui` and `headless_png.rs`.
- [x] Consecutive dynamic render passes on `record_blit` emit an explicit `GlobalBarrier` on `RENDER_TARGET` when `retained` is `None`.
- [x] Atlas deltas are queued FIFO (never dropped across multi-UI-tick intervals) and committed only after `HostGpu::submit` succeeds.
- [x] Zero `wait_idle()` calls on steady-state frames, dirty mesh updates, or atlas updates/replacements.
- [x] `retained_frame` is always copied before overlay draws on both `record_direct_copy` and `record_blit`.
