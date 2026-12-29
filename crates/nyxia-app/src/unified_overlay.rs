//! Dedicated `egui::Context` host that drives all in-game overlays (`F3` performance HUD,
//! shader compilation pill, corner toasts, and interactive `Shift+Tab` menu) directly into
//! [`nyxia_d3d12::NativeSwapchainPresenter`]'s zero-readback indexed-mesh GPU compositor (`#1166`).
//!
//! Keeping a dedicated `egui::Context` avoids interfering with `eframe`'s main viewport painting
//! while sharing the exact same `overlay::*` and `perf_hud::*` widgets as the readback fallback.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::{Duration, Instant};

use egui::epaint::{ClippedPrimitive, ImageData, Primitive};
use egui::{
    Color32, CursorIcon, Event, Key, OutputCommand, Pos2, RawInput, Rect, TextureId, Vec2,
    ViewportId, ViewportInfo,
};
use gantry_host_api::command::ScissorRect;
use nyxia_d3d12::{
    MAX_OVERLAY_MESH_DRAWS, OverlayAtlasUpdate, OverlayMeshDraw, OverlayMeshFrame,
    OverlayTextureId, OverlayVertex,
};

use crate::game_window::CompilationPillState;
use crate::overlay::{
    self, OverlayAction, OverlayParams, OverlayState, ToastNotification, render_compilation_pill,
    render_in_game_overlay, render_toast,
};
use crate::perf_hud::{FrameTimeHistory, PerfHudSnapshot, PerfOverlayLevel, render_perf_hud};
use crate::theme::{self, ThemePalette};

/// Minimum interval between steady-state non-interactive HUD refreshes when only telemetry ticks.
const HUD_UPDATE_INTERVAL: Duration = Duration::from_millis(100);
/// Minimum interval between animated compilation pill ticks (~20 Hz) when non-interactive.
const PILL_UPDATE_INTERVAL: Duration = Duration::from_millis(50);
/// Maximum texture side requested from `egui`'s font atlas (matches `MAX_OVERLAY_ATLAS_DIM`).
const MAX_OVERLAY_FONT_ATLAS_SIDE: usize = 4096;

/// Output of one [`UnifiedOverlayHost::update`] step.
#[derive(Default)]
pub(crate) struct UnifiedOverlayStep {
    /// Interactive actions emitted by `Shift+Tab` during this step (empty when closed).
    pub(crate) action: OverlayAction,
    /// FIFO atlas texture updates (`SetFull` / `SetSubRect` / `Free`) to enqueue on the presenter.
    pub(crate) atlas_updates: Vec<OverlayAtlasUpdate>,
    /// New mesh frame snapshot to push to the presenter (`Some(Some(frame))` to show/update,
    /// `Some(None)` to clear, `None` when steady-state geometry is unchanged).
    pub(crate) frame_update: Option<Option<OverlayMeshFrame>>,
    /// `true` whenever visual output changed this step (atlas updates or new/cleared mesh frame).
    pub(crate) changed: bool,
    /// `true` when the dedicated `egui` context requested an immediate follow-up repaint
    /// (for animations, hover transitions, or multi-pass layout settling).
    pub(crate) needs_repaint: bool,
}

/// Inputs bundled for one [`UnifiedOverlayHost::update`] tick.
pub(crate) struct UnifiedOverlayInputs<'a> {
    pub(crate) now: Instant,
    pub(crate) session_id: u64,
    pub(crate) surface_w: u32,
    pub(crate) surface_h: u32,
    pub(crate) palette: &'a ThemePalette,
    pub(crate) overlay_state: &'a mut OverlayState,
    pub(crate) overlay_params: &'a OverlayParams<'a>,
    pub(crate) perf_level: PerfOverlayLevel,
    pub(crate) frame_history: &'a FrameTimeHistory,
    pub(crate) perf_snap: Option<&'a PerfHudSnapshot>,
    pub(crate) compilation_pill: Option<&'a CompilationPillState>,
    pub(crate) frame_stall: Option<Duration>,
    pub(crate) toast: Option<&'a ToastNotification>,
}

/// Dedicated `egui::Context` host translating Nyxia's in-game overlays into neutral GPU mesh
/// frames and FIFO RGBA8 atlas deltas.
pub(crate) struct UnifiedOverlayHost {
    ctx: egui::Context,
    applied_palette_key: Option<(Color32, Color32)>,
    texture_ids: HashMap<TextureId, OverlayTextureId>,
    next_texture_id: u64,
    pending_frees: Vec<OverlayTextureId>,
    generation: u64,
    last_frame_hash: Option<[u8; 32]>,
    has_active_frame: bool,
    was_interactive: bool,
    cursor_override_active: bool,
    last_hud_tick: Option<Instant>,
    last_pill_tick: Option<Instant>,
    last_non_interactive_key: Option<[u8; 32]>,
}

impl Default for UnifiedOverlayHost {
    fn default() -> Self {
        Self::new()
    }
}

impl UnifiedOverlayHost {
    /// Construct a new dedicated overlay host with its own isolated `egui::Context`.
    #[must_use]
    pub(crate) fn new() -> Self {
        Self {
            ctx: egui::Context::default(),
            applied_palette_key: None,
            texture_ids: HashMap::new(),
            next_texture_id: 1,
            pending_frees: Vec::new(),
            generation: 0,
            last_frame_hash: None,
            has_active_frame: false,
            was_interactive: false,
            cursor_override_active: false,
            last_hud_tick: None,
            last_pill_tick: None,
            last_non_interactive_key: None,
        }
    }

    /// Clear any active GPU mesh frame once (e.g. when leaving native presentation or hiding all
    /// overlays), resetting any viewport cursor override left behind by an interactive overlay.
    pub(crate) fn clear_if_active(
        &mut self,
        vp_ctx: Option<&egui::Context>,
    ) -> Option<Option<OverlayMeshFrame>> {
        self.reset_cursor_if_needed(vp_ctx);
        self.was_interactive = false;
        self.last_non_interactive_key = None;
        self.last_hud_tick = None;
        self.last_pill_tick = None;
        if self.has_active_frame {
            self.has_active_frame = false;
            self.last_frame_hash = None;
            Some(None)
        } else {
            None
        }
    }

    /// Drain any deferred atlas frees accumulated from a prior frame (used when clearing/hiding).
    pub(crate) fn take_pending_frees(&mut self) -> Vec<OverlayAtlasUpdate> {
        self.pending_frees
            .drain(..)
            .map(|id| OverlayAtlasUpdate::Free { id })
            .collect()
    }

    /// Reset the dedicated `egui::Context` after a same-frame gate flip or dropped atlas delivery
    /// (for example, toggling display mode / native presentation off from `Shift+Tab` during a pass
    /// that already consumed `textures_delta`).
    ///
    /// Returns `Free` updates for every previously allocated atlas ID so the presenter releases any
    /// live GPU textures, while preserving monotonic `next_texture_id` and `generation` counters so
    /// re-entering native presentation re-emits fresh `SetFull` atlas uploads with zero stale IDs.
    pub(crate) fn reset_for_gate_flip(
        &mut self,
        vp_ctx: Option<&egui::Context>,
    ) -> Vec<OverlayAtlasUpdate> {
        self.reset_cursor_if_needed(vp_ctx);
        let mut seen = HashSet::new();
        let mut frees = Vec::new();
        for id in self
            .texture_ids
            .values()
            .copied()
            .chain(self.pending_frees.drain(..))
        {
            if seen.insert(id) {
                frees.push(OverlayAtlasUpdate::Free { id });
            }
        }
        self.ctx = egui::Context::default();
        self.applied_palette_key = None;
        self.texture_ids.clear();
        self.last_frame_hash = None;
        self.has_active_frame = false;
        self.was_interactive = false;
        self.last_non_interactive_key = None;
        self.last_hud_tick = None;
        self.last_pill_tick = None;
        frees
    }

    /// Step the dedicated overlay context using input cloned from `vp_ctx` (the parent `eframe`
    /// viewport whose child Win32 presentation `HWND` is `HTTRANSPARENT`).
    pub(crate) fn update(
        &mut self,
        vp_ctx: &egui::Context,
        inputs: UnifiedOverlayInputs<'_>,
    ) -> UnifiedOverlayStep {
        let interactive = inputs.overlay_state.open;
        let has_hud = inputs.perf_level != PerfOverlayLevel::Off && inputs.perf_snap.is_some();
        let has_pill = inputs
            .compilation_pill
            .is_some_and(|p| p.fade_alpha.is_finite() && p.fade_alpha > 0.0);
        let has_toast = inputs.toast.is_some_and(|t| t.is_active(inputs.now));

        if inputs.surface_w == 0
            || inputs.surface_h == 0
            || (!interactive && !has_hud && !has_pill && !has_toast)
        {
            let frame_update = self.clear_if_active(Some(vp_ctx));
            let atlas_updates = self.take_pending_frees();
            let changed = frame_update.is_some() || !atlas_updates.is_empty();
            return UnifiedOverlayStep {
                action: OverlayAction::default(),
                atlas_updates,
                frame_update,
                changed,
                needs_repaint: false,
            };
        }

        let ppp = vp_ctx.pixels_per_point().clamp(0.5, 4.0);
        let just_opened = interactive && !self.was_interactive;

        // When Shift+Tab is closed, gate non-interactive passes on state changes + bounded cadence
        // so steady-state gameplay incurs zero redundant egui tessellation or GPU uploads.
        if !interactive {
            let state_key = compute_non_interactive_key(&inputs, ppp);
            let state_changed = self.last_non_interactive_key != Some(state_key)
                || self.was_interactive
                || !self.has_active_frame;
            let pill_due = has_pill
                && self.last_pill_tick.is_none_or(|t| {
                    inputs.now.saturating_duration_since(t) >= PILL_UPDATE_INTERVAL
                });
            let hud_due = has_hud
                && self
                    .last_hud_tick
                    .is_none_or(|t| inputs.now.saturating_duration_since(t) >= HUD_UPDATE_INTERVAL);
            if !state_changed && !pill_due && !hud_due {
                self.reset_cursor_if_needed(Some(vp_ctx));
                return UnifiedOverlayStep::default();
            }
            self.last_non_interactive_key = Some(state_key);
            if has_pill {
                self.last_pill_tick = Some(inputs.now);
            } else {
                self.last_pill_tick = None;
            }
            if has_hud {
                self.last_hud_tick = Some(inputs.now);
            } else {
                self.last_hud_tick = None;
            }
        } else {
            self.last_non_interactive_key = None;
            self.last_hud_tick = None;
            self.last_pill_tick = None;
        }

        let raw_input = build_overlay_raw_input(
            vp_ctx,
            inputs.surface_w,
            inputs.surface_h,
            ppp,
            interactive,
            just_opened,
        );
        self.was_interactive = interactive;

        let mut step = self.run_raw_pass(raw_input, ppp, inputs);

        // Forward cursor icon + clipboard commands back to the host viewport.
        if interactive {
            vp_ctx.set_cursor_icon(step.cursor_icon);
            self.cursor_override_active = true;
        } else {
            self.reset_cursor_if_needed(Some(vp_ctx));
        }
        forward_clipboard_commands(vp_ctx, &mut step.pending_copy_texts);

        UnifiedOverlayStep {
            action: step.action,
            atlas_updates: step.atlas_updates,
            frame_update: step.frame_update,
            changed: step.changed,
            needs_repaint: step.needs_repaint,
        }
    }

    fn reset_cursor_if_needed(&mut self, vp_ctx: Option<&egui::Context>) {
        if self.cursor_override_active {
            if let Some(ctx) = vp_ctx {
                ctx.set_cursor_icon(CursorIcon::Default);
            }
            self.cursor_override_active = false;
        }
    }

    /// Core `egui::Context::run_pass` + tessellation + neutral conversion (usable directly from
    /// deterministic CPU-only unit tests without an `eframe` host context).
    pub(crate) fn run_raw_pass(
        &mut self,
        raw_input: RawInput,
        ppp: f32,
        inputs: UnifiedOverlayInputs<'_>,
    ) -> RawPassResult {
        let dark = inputs.palette.for_dark_overlay();
        let palette_key = (dark.bg_canvas, dark.accent);
        if self.applied_palette_key != Some(palette_key) {
            theme::apply_nyxia_theme(&self.ctx, inputs.palette, true);
            self.applied_palette_key = Some(palette_key);
        }

        let mut action = OverlayAction::default();
        let mut full_output = self.ctx.run_pass(raw_input, |ctx| {
            if let Some(snap) = inputs.perf_snap
                && inputs.perf_level != PerfOverlayLevel::Off
            {
                render_perf_hud(
                    ctx,
                    inputs.session_id,
                    inputs.perf_level,
                    inputs.palette,
                    inputs.frame_history,
                    snap,
                );
            }
            if let Some(pill) = inputs.compilation_pill {
                render_compilation_pill(
                    ctx,
                    inputs.session_id,
                    inputs.palette,
                    pill,
                    inputs.frame_stall,
                );
            }
            if let Some(toast) = inputs.toast
                && toast.is_active(inputs.now)
            {
                render_toast(ctx, inputs.session_id, inputs.palette, toast, inputs.now);
            }
            if inputs.overlay_state.open {
                action = render_in_game_overlay(
                    ctx,
                    inputs.palette,
                    inputs.overlay_state,
                    inputs.overlay_params,
                );
            }
        });

        let pending_copy_texts = collect_copy_text_commands(&full_output.platform_output.commands);
        let cursor_icon = full_output.platform_output.cursor_icon;
        let needs_repaint = full_output
            .viewport_output
            .get(&ViewportId::ROOT)
            .is_some_and(|vo| vo.repaint_delay <= Duration::from_millis(50));

        // Flush frees deferred from the previous frame before applying this frame's `set` deltas,
        // and defer this frame's `free` list until the next step so no in-flight draw can race a
        // freed texture.
        let mut atlas_updates = self.take_pending_frees();
        let (set_updates, next_frees) = translate_textures_delta(
            &mut self.texture_ids,
            &mut self.next_texture_id,
            &full_output.textures_delta,
        );
        atlas_updates.extend(set_updates);
        self.pending_frees.extend(next_frees);
        full_output.textures_delta.clear();

        let effective_ppp =
            if full_output.pixels_per_point.is_finite() && full_output.pixels_per_point > 0.0 {
                full_output.pixels_per_point
            } else {
                ppp
            };
        let primitives = self.ctx.tessellate(full_output.shapes, effective_ppp);
        let screen_size_points = [
            (inputs.surface_w as f32 / effective_ppp).max(1.0),
            (inputs.surface_h as f32 / effective_ppp).max(1.0),
        ];
        let (vertices, indices, draws) = translate_primitives(
            &primitives,
            &self.texture_ids,
            effective_ppp,
            inputs.surface_w,
            inputs.surface_h,
        );

        let (frame_update, frame_changed) = if draws.is_empty() {
            if self.has_active_frame {
                self.has_active_frame = false;
                self.last_frame_hash = None;
                (Some(None), true)
            } else {
                (None, false)
            }
        } else {
            let hash = hash_mesh_geometry(
                inputs.surface_w,
                inputs.surface_h,
                screen_size_points,
                &vertices,
                &indices,
                &draws,
            );
            if self.last_frame_hash == Some(hash)
                && self.has_active_frame
                && atlas_updates.is_empty()
            {
                (None, false)
            } else {
                self.generation = self.generation.wrapping_add(1).max(1);
                self.last_frame_hash = Some(hash);
                self.has_active_frame = true;
                (
                    Some(Some(OverlayMeshFrame {
                        generation: self.generation,
                        screen_size_points,
                        vertices: Arc::from(vertices),
                        indices: Arc::from(indices),
                        draws: Arc::from(draws),
                    })),
                    true,
                )
            }
        };

        let changed = frame_changed || !atlas_updates.is_empty();
        RawPassResult {
            action,
            atlas_updates,
            frame_update,
            changed,
            needs_repaint,
            cursor_icon,
            pending_copy_texts,
        }
    }
}

/// Detailed result from [`UnifiedOverlayHost::run_raw_pass`] (including cursor/clipboard output
/// for deterministic tests).
pub(crate) struct RawPassResult {
    pub(crate) action: OverlayAction,
    pub(crate) atlas_updates: Vec<OverlayAtlasUpdate>,
    pub(crate) frame_update: Option<Option<OverlayMeshFrame>>,
    pub(crate) changed: bool,
    pub(crate) needs_repaint: bool,
    #[allow(dead_code)]
    pub(crate) cursor_icon: CursorIcon,
    pub(crate) pending_copy_texts: Vec<String>,
}

/// Build an isolated [`RawInput`] for the dedicated overlay `egui::Context` by cloning timing,
/// DPI scale, logical screen extent, and (when `interactive`) pointer/wheel/keyboard events from
/// the parent `eframe` viewport context.
pub(crate) fn build_overlay_raw_input(
    vp_ctx: &egui::Context,
    surface_w: u32,
    surface_h: u32,
    ppp: f32,
    interactive: bool,
    just_opened: bool,
) -> RawInput {
    let screen_w = (surface_w as f32 / ppp).max(1.0);
    let screen_h = (surface_h as f32 / ppp).max(1.0);
    let screen_rect = Rect::from_min_size(Pos2::ZERO, Vec2::new(screen_w, screen_h));

    let (time, predicted_dt, focused, events) = vp_ctx.input(|i| {
        let mut events = if interactive {
            i.raw
                .events
                .iter()
                .filter(|ev| {
                    // Never forward the opening Shift+Tab press into the overlay context so Tab
                    // does not immediately advance keyboard focus when the menu opens.
                    if just_opened
                        && matches!(
                            ev,
                            Event::Key {
                                key: Key::Tab,
                                modifiers,
                                ..
                            } if modifiers.shift
                        )
                    {
                        return false;
                    }
                    true
                })
                .cloned()
                .collect::<Vec<_>>()
        } else {
            Vec::new()
        };
        if just_opened
            && !events.iter().any(|ev| matches!(ev, Event::PointerMoved(_)))
            && let Some(pos) = i.pointer.hover_pos()
        {
            events.push(Event::PointerMoved(pos));
        }
        (i.time, i.raw.predicted_dt, interactive && i.focused, events)
    });

    let vp_info = ViewportInfo {
        native_pixels_per_point: Some(ppp),
        focused: Some(focused),
        ..Default::default()
    };

    RawInput {
        viewport_id: ViewportId::ROOT,
        viewports: std::iter::once((ViewportId::ROOT, vp_info)).collect(),
        screen_rect: Some(screen_rect),
        max_texture_side: Some(MAX_OVERLAY_FONT_ATLAS_SIDE),
        time: Some(time),
        predicted_dt,
        events,
        focused,
        ..Default::default()
    }
}

fn collect_copy_text_commands(commands: &[OutputCommand]) -> Vec<String> {
    commands
        .iter()
        .filter_map(|cmd| match cmd {
            OutputCommand::CopyText(text) if !text.is_empty() => Some(text.clone()),
            _ => None,
        })
        .collect()
}

fn forward_clipboard_commands(vp_ctx: &egui::Context, texts: &mut Vec<String>) {
    for text in texts.drain(..) {
        let _ = arboard::Clipboard::new().and_then(|mut cb| cb.set_text(text.clone()));
        vp_ctx.copy_text(text);
    }
}

/// Translate `egui`'s [`egui::TexturesDelta`] into FIFO [`OverlayAtlasUpdate`] commands and a
/// deferred list of [`OverlayTextureId`]s to free on the subsequent step.
pub(crate) fn translate_textures_delta(
    texture_ids: &mut HashMap<TextureId, OverlayTextureId>,
    next_texture_id: &mut u64,
    delta: &egui::TexturesDelta,
) -> (Vec<OverlayAtlasUpdate>, Vec<OverlayTextureId>) {
    let mut updates = Vec::with_capacity(delta.set.len());
    for (egui_id, deltas) in &delta.set {
        for image_delta in deltas {
            let ImageData::Color(color_img) = &image_delta.image;
            let width = u32::try_from(color_img.width()).unwrap_or(0);
            let height = u32::try_from(color_img.height()).unwrap_or(0);
            if width == 0 || height == 0 {
                continue;
            }
            let pixels = color_img.pixels();
            let mut rgba = Vec::with_capacity(pixels.len().saturating_mul(4));
            for px in pixels {
                rgba.extend_from_slice(&px.to_array());
            }
            let rgba8: Arc<[u8]> = Arc::from(rgba);

            if let Some([px, py]) = image_delta.pos {
                let Some(&id) = texture_ids.get(egui_id) else {
                    continue;
                };
                let (Ok(x), Ok(y)) = (u32::try_from(px), u32::try_from(py)) else {
                    continue;
                };
                updates.push(OverlayAtlasUpdate::SetSubRect {
                    id,
                    x,
                    y,
                    width,
                    height,
                    rgba8,
                });
            } else {
                let id = *texture_ids.entry(*egui_id).or_insert_with(|| {
                    let id = OverlayTextureId(*next_texture_id);
                    *next_texture_id = next_texture_id.wrapping_add(1).max(1);
                    id
                });
                updates.push(OverlayAtlasUpdate::SetFull {
                    id,
                    width,
                    height,
                    rgba8,
                });
            }
        }
    }

    let mut deferred_frees = Vec::with_capacity(delta.free.len());
    for egui_id in &delta.free {
        if let Some(id) = texture_ids.remove(egui_id) {
            deferred_frees.push(id);
        }
    }
    (updates, deferred_frees)
}

/// Convert tessellated `egui` [`ClippedPrimitive`]s into packed [`OverlayVertex`], `u32` indices,
/// and clamped physical-pixel [`OverlayMeshDraw`] slices.
///
/// Any non-`Mesh` primitive (such as `Primitive::Callback`) fails closed by skipping cleanly
/// without panicking.
pub(crate) fn translate_primitives(
    primitives: &[ClippedPrimitive],
    texture_ids: &HashMap<TextureId, OverlayTextureId>,
    ppp: f32,
    surface_w: u32,
    surface_h: u32,
) -> (Vec<OverlayVertex>, Vec<u32>, Vec<OverlayMeshDraw>) {
    let mut vertices: Vec<OverlayVertex> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();
    let mut draws: Vec<OverlayMeshDraw> = Vec::new();
    if surface_w == 0 || surface_h == 0 || !ppp.is_finite() || ppp <= 0.0 {
        return (vertices, indices, draws);
    }

    for ClippedPrimitive {
        clip_rect,
        primitive,
    } in primitives
    {
        if draws.len() >= MAX_OVERLAY_MESH_DRAWS {
            break;
        }
        let Primitive::Mesh(mesh) = primitive else {
            // Fail closed on non-Mesh custom paint callbacks without panicking.
            continue;
        };
        if mesh.vertices.is_empty() || mesh.indices.is_empty() {
            continue;
        }
        let Some(&texture_id) = texture_ids.get(&mesh.texture_id) else {
            continue;
        };
        let Some(scissor) = clip_rect_to_physical_scissor(*clip_rect, ppp, surface_w, surface_h)
        else {
            continue;
        };
        let Ok(base_vertex) = i32::try_from(vertices.len()) else {
            break;
        };
        let Ok(first_index) = u32::try_from(indices.len()) else {
            break;
        };
        let Ok(index_count) = u32::try_from(mesh.indices.len()) else {
            break;
        };

        vertices.reserve(mesh.vertices.len());
        for v in &mesh.vertices {
            vertices.push(OverlayVertex {
                pos: [v.pos.x, v.pos.y],
                uv: [v.uv.x, v.uv.y],
                color: v.color.to_array(),
            });
        }
        indices.extend_from_slice(&mesh.indices);
        draws.push(OverlayMeshDraw {
            texture_id,
            scissor,
            first_index,
            index_count,
            base_vertex,
        });
    }

    (vertices, indices, draws)
}

/// Convert an `egui` logical-point clip rectangle into a clamped physical-pixel [`ScissorRect`],
/// returning `None` if the resulting region is empty or off-screen.
#[must_use]
pub(crate) fn clip_rect_to_physical_scissor(
    clip_rect: Rect,
    ppp: f32,
    surface_w: u32,
    surface_h: u32,
) -> Option<ScissorRect> {
    if surface_w == 0 || surface_h == 0 || !ppp.is_finite() || ppp <= 0.0 {
        return None;
    }
    let min_x = clip_rect.min.x * ppp;
    let min_y = clip_rect.min.y * ppp;
    let max_x = clip_rect.max.x * ppp;
    let max_y = clip_rect.max.y * ppp;
    if !min_x.is_finite() && !max_x.is_finite() {
        return None;
    }
    let x0 = if min_x.is_nan() {
        0
    } else {
        min_x.floor().clamp(0.0, surface_w as f32) as u32
    };
    let y0 = if min_y.is_nan() {
        0
    } else {
        min_y.floor().clamp(0.0, surface_h as f32) as u32
    };
    let x1 = if max_x.is_nan() {
        0
    } else {
        max_x.ceil().clamp(0.0, surface_w as f32) as u32
    };
    let y1 = if max_y.is_nan() {
        0
    } else {
        max_y.ceil().clamp(0.0, surface_h as f32) as u32
    };
    let w = x1.saturating_sub(x0);
    let h = y1.saturating_sub(y0);
    if w == 0 || h == 0 {
        return None;
    }
    Some(ScissorRect {
        x: x0 as i32,
        y: y0 as i32,
        width: w,
        height: h,
    })
}

fn compute_non_interactive_key(inputs: &UnifiedOverlayInputs<'_>, ppp: f32) -> [u8; 32] {
    let dark = inputs.palette.for_dark_overlay();
    let mut h = blake3::Hasher::new();
    h.update(&inputs.surface_w.to_le_bytes());
    h.update(&inputs.surface_h.to_le_bytes());
    h.update(&ppp.to_bits().to_le_bytes());
    h.update(&dark.bg_canvas.to_array());
    h.update(&dark.accent.to_array());
    h.update(&[inputs.perf_level as u8]);
    if let Some(pill) = inputs.compilation_pill {
        h.update(&[1]);
        h.update(&pill.created_in_burst.to_le_bytes());
        h.update(&pill.total_created.to_le_bytes());
        h.update(&pill.psos_prepared_in_burst.to_le_bytes());
        h.update(&pill.psos_prepared_total.to_le_bytes());
        h.update(&[u8::from(pill.active)]);
        h.update(&((pill.fade_alpha * 100.0).round() as i32).to_le_bytes());
        let stall_secs = inputs
            .frame_stall
            .filter(|&d| d >= overlay::COMPILATION_PILL_STALL_FEEDBACK_THRESHOLD)
            .map_or(0u64, |d| d.as_secs());
        h.update(&stall_secs.to_le_bytes());
    } else {
        h.update(&[0]);
    }
    if let Some(toast) = inputs.toast
        && toast.is_active(inputs.now)
    {
        h.update(&[1, u8::from(toast.is_error)]);
        h.update(toast.message.as_bytes());
    } else {
        h.update(&[0]);
    }
    *h.finalize().as_bytes()
}

fn hash_mesh_geometry(
    surface_w: u32,
    surface_h: u32,
    screen_size_points: [f32; 2],
    vertices: &[OverlayVertex],
    indices: &[u32],
    draws: &[OverlayMeshDraw],
) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(&surface_w.to_le_bytes());
    h.update(&surface_h.to_le_bytes());
    h.update(&screen_size_points[0].to_bits().to_le_bytes());
    h.update(&screen_size_points[1].to_bits().to_le_bytes());
    h.update(&(draws.len() as u64).to_le_bytes());
    for d in draws {
        h.update(&d.texture_id.0.to_le_bytes());
        h.update(&d.scissor.x.to_le_bytes());
        h.update(&d.scissor.y.to_le_bytes());
        h.update(&d.scissor.width.to_le_bytes());
        h.update(&d.scissor.height.to_le_bytes());
        h.update(&d.first_index.to_le_bytes());
        h.update(&d.index_count.to_le_bytes());
        h.update(&d.base_vertex.to_le_bytes());
    }
    h.update(&(vertices.len() as u64).to_le_bytes());
    for v in vertices {
        h.update(&v.pos[0].to_bits().to_le_bytes());
        h.update(&v.pos[1].to_bits().to_le_bytes());
        h.update(&v.uv[0].to_bits().to_le_bytes());
        h.update(&v.uv[1].to_bits().to_le_bytes());
        h.update(&v.color);
    }
    h.update(&(indices.len() as u64).to_le_bytes());
    for idx in indices {
        h.update(&idx.to_le_bytes());
    }
    *h.finalize().as_bytes()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::MouseReleaseShortcut;
    use crate::input_mapping::InputMapping;
    use crate::native_surface::NativePresentStatus;
    use crate::theme::ThemeId;
    use crate::upscale::{FrameCapMode, UpscalerBackend, UpscalerQuality};
    use nyxia_os::{GamepadState, MAX_GAMEPAD_SLOTS};

    fn sample_overlay_params<'a>(
        hw_slots: &'a [GamepadState; MAX_GAMEPAD_SLOTS],
        input_mapping: &'a InputMapping,
        logs: &'a [String],
    ) -> OverlayParams<'a> {
        OverlayParams {
            session_id: 7,
            title_name: "Clean-Room Test",
            adapter_name: "Stub Vulkan GPU",
            fullscreen: false,
            always_on_top: false,
            preserve_aspect_ratio: true,
            native_vulkan_present_enabled: true,
            show_compilation_indicator: true,
            native_present_status: NativePresentStatus::ActiveGpuOverlay,
            mouse_capture_enabled: false,
            mouse_captured: false,
            mouse_release_shortcut: MouseReleaseShortcut::CtrlAlt,
            frame_cap_mode: FrameCapMode::Fps60,
            upscaler_backend: UpscalerBackend::Off,
            upscaler_quality: UpscalerQuality::Quality,
            upscaler_sharpness: 0.5,
            perf_level: PerfOverlayLevel::Minimal,
            audio_volume: 0.8,
            audio_muted: false,
            has_audio: true,
            can_pause: true,
            is_paused: false,
            hw_slots,
            input_mapping,
            bench_active_page: None,
            bench_report_running: false,
            bench_report_status: None,
            bench_report: None,
            open_issue_status: None,
            show_runtime_logs: false,
            logs_snapshot: logs,
        }
    }

    fn raw_input_for(w: f32, h: f32, time: f64, events: Vec<Event>) -> RawInput {
        RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(w, h))),
            max_texture_side: Some(MAX_OVERLAY_FONT_ATLAS_SIDE),
            time: Some(time),
            predicted_dt: 1.0 / 60.0,
            focused: true,
            events,
            ..Default::default()
        }
    }

    #[test]
    fn non_interactive_hud_and_toast_emit_atlas_once_then_steady_state_skips_reupload() {
        let mut host = UnifiedOverlayHost::new();
        let palette = ThemeId::EmeraldDark.palette();
        let hw_slots = [GamepadState::default(); MAX_GAMEPAD_SLOTS];
        let input_mapping = InputMapping::default();
        let logs = Vec::new();
        let params = sample_overlay_params(&hw_slots, &input_mapping, &logs);
        let mut overlay_state = OverlayState::default();
        let mut hist = FrameTimeHistory::default();
        hist.push_frame_ms(16.6);
        let snap = PerfHudSnapshot {
            fps: 60.0,
            frame_time_ms: 16.6,
            one_percent_low_fps: 58.0,
            cpu_frame_ms: Some(16.6),
            dropped_frame_intervals: 0,
            gpu_frame_ms: Some(0.35),
            gpu_util_pct: None,
            dedicated_vram: None,
            device_memory_budget: None,
            system_mem: Default::default(),
            milestones: Default::default(),
            resources: None,
            shader_cache: None,
            fssm_fallbacks: Default::default(),
            validation_errors: 0,
            guest_faults: None,
            present_mode_label: NativePresentStatus::ActiveGpuOverlay.label(),
            nyxia_sha: "abc1234",
            gantry_sha: "def5678",
        };
        let now = Instant::now();
        let toast = ToastNotification::new("Saved screenshot: shot.png", false, now);

        // Pass 0..=2 settle anchored Area widths and create the font atlas; pass 3 is guaranteed
        // steady-state with zero atlas updates and zero geometry regeneration.
        let mut saw_set_full = false;
        let mut last_frame = None;
        for pass in 0..4 {
            let res = host.run_raw_pass(
                raw_input_for(1280.0, 720.0, 0.5, Vec::new()),
                1.0,
                UnifiedOverlayInputs {
                    now,
                    session_id: 7,
                    surface_w: 1280,
                    surface_h: 720,
                    palette: &palette,
                    overlay_state: &mut overlay_state,
                    overlay_params: &params,
                    perf_level: PerfOverlayLevel::Minimal,
                    frame_history: &hist,
                    perf_snap: Some(&snap),
                    compilation_pill: None,
                    frame_stall: None,
                    toast: Some(&toast),
                },
            );
            if res
                .atlas_updates
                .iter()
                .any(|u| matches!(u, OverlayAtlasUpdate::SetFull { .. }))
            {
                saw_set_full = true;
            }
            let got_frame_update = res.frame_update.is_some();
            if let Some(Some(frame)) = res.frame_update {
                assert!(!frame.vertices.is_empty());
                assert!(!frame.indices.is_empty());
                assert!(!frame.draws.is_empty());
                for d in frame.draws.iter() {
                    assert!(d.scissor.x >= 0 && d.scissor.y >= 0);
                    assert!(d.scissor.x as u32 + d.scissor.width <= 1280);
                    assert!(d.scissor.y as u32 + d.scissor.height <= 720);
                }
                last_frame = Some(frame);
            }
            if pass == 3 {
                assert!(
                    res.atlas_updates.is_empty(),
                    "steady-state pass must emit zero atlas updates"
                );
                assert!(
                    !got_frame_update,
                    "identical steady-state geometry must not bump generation"
                );
            }
        }
        assert!(saw_set_full, "first pass must emit font atlas SetFull");
        assert!(last_frame.is_some());

        // clear_if_active emits Some(None) once, then None.
        assert!(matches!(host.clear_if_active(None), Some(None)));
        assert!(host.clear_if_active(None).is_none());
    }

    #[test]
    fn interactive_shift_tab_receives_pointer_click_and_emits_resume_action() {
        let mut host = UnifiedOverlayHost::new();
        let palette = ThemeId::EmeraldDark.palette();
        let hw_slots = [GamepadState::default(); MAX_GAMEPAD_SLOTS];
        let input_mapping = InputMapping::default();
        let logs = Vec::new();
        let params = sample_overlay_params(&hw_slots, &input_mapping, &logs);
        let mut overlay_state = OverlayState {
            open: true,
            page: overlay::OverlayPage::Menu,
        };
        let hist = FrameTimeHistory::default();
        let now = Instant::now();

        // Warm up two passes so Shift+Tab layout stabilizes and inspect the Resume button's rect
        // by locating the "Display" / "Resume" label in `egui` output.
        for _ in 0..2 {
            let res = host.run_raw_pass(
                raw_input_for(1280.0, 720.0, 1.0, Vec::new()),
                1.0,
                UnifiedOverlayInputs {
                    now,
                    session_id: 7,
                    surface_w: 1280,
                    surface_h: 720,
                    palette: &palette,
                    overlay_state: &mut overlay_state,
                    overlay_params: &params,
                    perf_level: PerfOverlayLevel::Off,
                    frame_history: &hist,
                    perf_snap: None,
                    compilation_pill: None,
                    frame_stall: None,
                    toast: None,
                },
            );
            assert!(res.frame_update.is_some() || !res.atlas_updates.is_empty());
        }

        // The centered Shift+Tab modal is 660x440 inside 1280x720 (top-left=(310, 140),
        // header=48px, Resume primary button sits near the right side of the header around
        // x=910, y=164). Sweep a click across the right header button to confirm interactive
        // pointer forwarding through the dedicated context produces `OverlayAction::resume`.
        let mut resumed = false;
        for probe_x in [925.0_f32, 900.0, 880.0, 855.0] {
            let pos = Pos2::new(probe_x, 164.0);
            let _ = host.run_raw_pass(
                raw_input_for(1280.0, 720.0, 1.02, vec![Event::PointerMoved(pos)]),
                1.0,
                UnifiedOverlayInputs {
                    now,
                    session_id: 7,
                    surface_w: 1280,
                    surface_h: 720,
                    palette: &palette,
                    overlay_state: &mut overlay_state,
                    overlay_params: &params,
                    perf_level: PerfOverlayLevel::Off,
                    frame_history: &hist,
                    perf_snap: None,
                    compilation_pill: None,
                    frame_stall: None,
                    toast: None,
                },
            );
            let down = host.run_raw_pass(
                raw_input_for(
                    1280.0,
                    720.0,
                    1.04,
                    vec![
                        Event::PointerMoved(pos),
                        Event::PointerButton {
                            pos,
                            button: egui::PointerButton::Primary,
                            pressed: true,
                            modifiers: egui::Modifiers::NONE,
                        },
                    ],
                ),
                1.0,
                UnifiedOverlayInputs {
                    now,
                    session_id: 7,
                    surface_w: 1280,
                    surface_h: 720,
                    palette: &palette,
                    overlay_state: &mut overlay_state,
                    overlay_params: &params,
                    perf_level: PerfOverlayLevel::Off,
                    frame_history: &hist,
                    perf_snap: None,
                    compilation_pill: None,
                    frame_stall: None,
                    toast: None,
                },
            );
            let up = host.run_raw_pass(
                raw_input_for(
                    1280.0,
                    720.0,
                    1.06,
                    vec![
                        Event::PointerMoved(pos),
                        Event::PointerButton {
                            pos,
                            button: egui::PointerButton::Primary,
                            pressed: false,
                            modifiers: egui::Modifiers::NONE,
                        },
                    ],
                ),
                1.0,
                UnifiedOverlayInputs {
                    now,
                    session_id: 7,
                    surface_w: 1280,
                    surface_h: 720,
                    palette: &palette,
                    overlay_state: &mut overlay_state,
                    overlay_params: &params,
                    perf_level: PerfOverlayLevel::Off,
                    frame_history: &hist,
                    perf_snap: None,
                    compilation_pill: None,
                    frame_stall: None,
                    toast: None,
                },
            );
            if down.action.resume || up.action.resume {
                resumed = true;
                break;
            }
        }
        assert!(
            resumed,
            "clicking Shift+Tab Resume button via dedicated egui::Context must emit action.resume"
        );
    }

    #[test]
    fn non_mesh_callback_primitive_and_invalid_scissors_fail_closed() {
        let map = HashMap::new();
        let cb_prim = ClippedPrimitive {
            clip_rect: Rect::from_min_max(Pos2::ZERO, Pos2::new(100.0, 100.0)),
            primitive: Primitive::Callback(egui::epaint::PaintCallback {
                rect: Rect::from_min_max(Pos2::ZERO, Pos2::new(100.0, 100.0)),
                callback: Arc::new(()),
            }),
        };
        let (v, i, d) = translate_primitives(&[cb_prim], &map, 1.0, 1280, 720);
        assert!(v.is_empty() && i.is_empty() && d.is_empty());

        // Off-screen and inverted clip rects return None.
        assert!(
            clip_rect_to_physical_scissor(
                Rect::from_min_max(Pos2::new(1300.0, 0.0), Pos2::new(1400.0, 100.0)),
                1.0,
                1280,
                720,
            )
            .is_none()
        );
        // Fractional HiDPI scissor clamps strictly within physical extent.
        let sc = clip_rect_to_physical_scissor(
            Rect::from_min_max(Pos2::new(-5.0, 10.2), Pos2::new(1000.0, 50.8)),
            1.5,
            1280,
            720,
        )
        .expect("clamped scissor");
        assert_eq!(
            sc,
            ScissorRect {
                x: 0,
                y: 15,
                width: 1280,
                height: 62,
            }
        );
    }

    #[test]
    fn copy_text_commands_are_extracted_ignoring_empty_and_other_commands() {
        let cmds = vec![
            OutputCommand::CopyText(String::new()),
            OutputCommand::CopyText("hello overlay".to_string()),
            OutputCommand::TextSelectionSettled("ignored".to_string()),
        ];
        assert_eq!(
            collect_copy_text_commands(&cmds),
            vec!["hello overlay".to_string()]
        );
    }

    #[test]
    fn reset_for_gate_flip_reemits_fresh_atlases_with_valid_draw_ids() {
        let mut host = UnifiedOverlayHost::new();
        let palette = ThemeId::EmeraldDark.palette();
        let hist = FrameTimeHistory::new(60);
        let hw_slots = [GamepadState::default(); MAX_GAMEPAD_SLOTS];
        let input_mapping = InputMapping::default();
        let logs = Vec::new();
        let params = sample_overlay_params(&hw_slots, &input_mapping, &logs);
        let mut overlay = OverlayState::default();
        overlay.open = true;
        let now = Instant::now();

        // Pass 1 emits initial SetFull atlas updates + draws, then simulate a same-frame gate flip
        // (e.g. toggling native presentation off from Shift+Tab) that drops pass 1 before delivery.
        let dropped = host.run_raw_pass(
            raw_input_for(1280.0, 720.0, 0.0, Vec::new()),
            1.0,
            UnifiedOverlayInputs {
                now,
                session_id: 1,
                surface_w: 1280,
                surface_h: 720,
                palette: &palette,
                overlay_state: &mut overlay,
                overlay_params: &params,
                perf_level: PerfOverlayLevel::Off,
                frame_history: &hist,
                perf_snap: None,
                compilation_pill: None,
                frame_stall: None,
                toast: None,
            },
        );
        let dropped_set_ids: HashSet<OverlayTextureId> = dropped
            .atlas_updates
            .iter()
            .filter_map(|u| match u {
                OverlayAtlasUpdate::SetFull { id, .. } => Some(*id),
                _ => None,
            })
            .collect();
        assert!(
            !dropped_set_ids.is_empty(),
            "first pass must emit initial SetFull atlas uploads"
        );
        let first_gen = host.generation;

        // Reset on the dropped-step gate flip: returns Frees for the old IDs without reusing them.
        let frees = host.reset_for_gate_flip(None);
        let freed_ids: HashSet<OverlayTextureId> = frees
            .iter()
            .filter_map(|u| match u {
                OverlayAtlasUpdate::Free { id } => Some(*id),
                _ => None,
            })
            .collect();
        assert_eq!(freed_ids, dropped_set_ids);

        // Re-entering native presentation on later frames (allowing egui Area layout to settle)
        // must emit fresh SetFull uploads with strictly newer monotonic IDs so a simulated
        // presenter has every texture referenced by the recovered frame's draws.
        let mut live_atlases = HashSet::new();
        let mut recovered_frame = None;
        for pass in 0..4u32 {
            let recovered = host.run_raw_pass(
                raw_input_for(1280.0, 720.0, 0.032 + f64::from(pass) * 0.016, Vec::new()),
                1.0,
                UnifiedOverlayInputs {
                    now: now + Duration::from_millis(32 + u64::from(pass) * 16),
                    session_id: 1,
                    surface_w: 1280,
                    surface_h: 720,
                    palette: &palette,
                    overlay_state: &mut overlay,
                    overlay_params: &params,
                    perf_level: PerfOverlayLevel::Off,
                    frame_history: &hist,
                    perf_snap: None,
                    compilation_pill: None,
                    frame_stall: None,
                    toast: None,
                },
            );
            for upd in &recovered.atlas_updates {
                if let OverlayAtlasUpdate::SetFull { id, .. } = upd {
                    assert!(
                        !dropped_set_ids.contains(id),
                        "re-emitted atlas IDs must stay monotonic and never reuse dropped IDs"
                    );
                    live_atlases.insert(*id);
                }
            }
            if let Some(Some(frame)) = recovered.frame_update {
                recovered_frame = Some(frame);
            }
        }
        assert!(
            !live_atlases.is_empty(),
            "passes after reset_for_gate_flip must re-emit SetFull atlas uploads"
        );
        let recovered_frame = recovered_frame.expect("recovered passes must emit a mesh frame");
        assert!(recovered_frame.generation > first_gen);
        assert!(!recovered_frame.draws.is_empty());
        for draw in recovered_frame.draws.iter() {
            assert!(
                live_atlases.contains(&draw.texture_id),
                "every recovered draw must reference a freshly uploaded atlas texture"
            );
        }
    }
}
