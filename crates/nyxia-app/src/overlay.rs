//! Live startup pipeline-preparation screen, translucent `Shift+Tab` in-game overlay,
//! and corner toast notifications for the pop-out game window.

use std::f32::consts::TAU;
use std::time::{Duration, Instant};

use egui::{
    Align, Align2, Area, Color32, CornerRadius, FontId, Margin, Order, Painter, Pos2, Rect,
    ScrollArea, Sense, Stroke, Vec2, Visuals,
};
use nyxia_d3d12::{
    ShaderDiskCacheLoadOutcome, ShaderDiskCacheLoadStatus, ShaderDiskCacheSaveOutcome,
};
use nyxia_os::{GamepadState, MAX_GAMEPAD_SLOTS};

use crate::bench::{BenchPage, BenchSuiteReport};
use crate::config::MouseReleaseShortcut;
use crate::game_window::CompilationPillState;
use crate::input_mapping::InputMapping;
use crate::native_surface::NativePresentStatus;
use crate::perf_hud::PerfOverlayLevel;
use crate::theme::{self, AnimatedButton, ButtonVariant, ThemePalette};
use crate::upscale::{FrameCapMode, UpscalerBackend, UpscalerQuality};

/// Sub-page currently displayed inside the `Shift+Tab` overlay.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OverlayPage {
    #[default]
    Menu,
    Display,
    Graphics,
    Audio,
    Controller,
    Performance,
}

/// Interactive state for one pop-out window's `Shift+Tab` overlay.
#[derive(Debug, Clone, Default)]
pub struct OverlayState {
    pub open: bool,
    pub page: OverlayPage,
}

impl OverlayState {
    /// Toggle overlay visibility, returning to the main menu whenever opened.
    pub fn toggle(&mut self) {
        self.open = !self.open;
        if self.open {
            self.page = OverlayPage::Menu;
        }
    }

    /// Close the overlay and reset its active page.
    pub fn close(&mut self) {
        self.open = false;
        self.page = OverlayPage::Menu;
    }
}

/// Non-intrusive corner toast notification (e.g. screenshot saved).
#[derive(Debug, Clone)]
pub struct ToastNotification {
    pub message: String,
    pub is_error: bool,
    pub expires_at: Instant,
}

impl ToastNotification {
    /// Default display duration for screenshot/status toasts.
    pub const DURATION: Duration = Duration::from_millis(2500);

    /// Construct a new toast expiring after [`Self::DURATION`].
    #[must_use]
    pub fn new(message: impl Into<String>, is_error: bool, now: Instant) -> Self {
        Self {
            message: message.into(),
            is_error,
            expires_at: now + Self::DURATION,
        }
    }

    /// Return whether the toast is still active at `now`.
    #[must_use]
    pub fn is_active(&self, now: Instant) -> bool {
        now < self.expires_at
    }
}

/// Actions emitted by [`render_in_game_overlay`] during one UI frame.
#[derive(Debug, Default)]
pub struct OverlayAction {
    pub resume: bool,
    pub restart_title: bool,
    pub return_to_library: bool,
    pub toggle_fullscreen: bool,
    pub toggle_always_on_top: bool,
    pub toggle_preserve_aspect: bool,
    pub toggle_native_vulkan_present: bool,
    pub toggle_compilation_indicator: bool,
    pub toggle_mouse_capture: bool,
    pub toggle_pause: bool,
    pub take_screenshot: bool,
    pub new_frame_cap: Option<FrameCapMode>,
    pub new_perf_level: Option<PerfOverlayLevel>,
    pub new_audio_volume: Option<f32>,
    pub new_audio_muted: Option<bool>,
    pub new_mouse_release_shortcut: Option<MouseReleaseShortcut>,
    pub new_upscaler_backend: Option<UpscalerBackend>,
    pub new_upscaler_quality: Option<UpscalerQuality>,
    pub new_upscaler_sharpness: Option<f32>,
    pub select_bench_page: Option<BenchPage>,
    pub run_bench_report: bool,
    pub toggle_logs: bool,
    pub open_hardware_issue: bool,
}

/// Read-only view of window/session state supplied to [`render_in_game_overlay`].
pub struct OverlayParams<'a> {
    pub session_id: u64,
    pub title_name: &'a str,
    pub adapter_name: &'a str,
    pub fullscreen: bool,
    pub always_on_top: bool,
    pub preserve_aspect_ratio: bool,
    pub native_vulkan_present_enabled: bool,
    pub show_compilation_indicator: bool,
    pub native_present_status: NativePresentStatus,
    pub mouse_capture_enabled: bool,
    pub mouse_captured: bool,
    pub mouse_release_shortcut: MouseReleaseShortcut,
    pub frame_cap_mode: FrameCapMode,
    pub upscaler_backend: UpscalerBackend,
    pub upscaler_quality: UpscalerQuality,
    pub upscaler_sharpness: f32,
    pub perf_level: PerfOverlayLevel,
    pub audio_volume: f32,
    pub audio_muted: bool,
    pub has_audio: bool,
    pub can_pause: bool,
    pub is_paused: bool,
    pub hw_slots: &'a [GamepadState; MAX_GAMEPAD_SLOTS],
    pub input_mapping: &'a InputMapping,
    pub bench_active_page: Option<BenchPage>,
    pub bench_report_running: bool,
    pub bench_report_status: Option<&'a Result<String, String>>,
    pub bench_report: Option<&'a BenchSuiteReport>,
    pub open_issue_status: Option<&'a Result<String, String>>,
    pub show_runtime_logs: bool,
    pub logs_snapshot: &'a [String],
}

/// Format an elapsed duration as `MM:SS` (expanding minutes past 99 naturally).
#[must_use]
pub fn format_elapsed_mm_ss(elapsed: Duration) -> String {
    let total_secs = elapsed.as_secs();
    let mins = total_secs / 60;
    let secs = total_secs % 60;
    format!("{mins:02}:{secs:02}")
}

/// Format the startup pipeline count line: `<N> graphics · <M> compute`.
#[must_use]
pub fn format_pipeline_counts(gfx_pipelines: u64, compute_pipelines: u64) -> String {
    format!("{gfx_pipelines} graphics · {compute_pipelines} compute")
}

/// Format the startup host-pipeline line: `Host pipelines: <N> graphics · <M> compute`.
///
/// These are host (Vulkan) pipelines actually materialized; under deferred pipeline creation
/// they stay at 0 until first bind. Never sum them with [`format_psos_prepared`].
#[must_use]
pub fn format_host_pipeline_counts(host_gfx: u64, host_compute: u64) -> String {
    format!(
        "Host pipelines: {}",
        format_pipeline_counts(host_gfx, host_compute)
    )
}

/// Format the startup prepared-PSO line: `PSOs prepared: <N>`.
///
/// Counts guest `Create*PipelineState` calls whose shaders were translated and validated.
#[must_use]
pub fn format_psos_prepared(prepared: u64) -> String {
    format!("PSOs prepared: {prepared}")
}

/// Format a byte count for concise startup progress display.
#[must_use]
pub fn format_cache_bytes(bytes: u64) -> String {
    const KIB: u64 = 1024;
    const MIB: u64 = 1024 * 1024;
    if bytes >= MIB {
        format!("{:.1} MiB", bytes as f64 / MIB as f64)
    } else if bytes >= KIB {
        format!("{:.1} KiB", bytes as f64 / KIB as f64)
    } else {
        format!("{bytes} B")
    }
}

/// Format the optional background shader-cache checkpoint line shown during long cold rebuilds.
#[must_use]
pub fn format_checkpoint_line(checkpoint: Option<ShaderDiskCacheSaveOutcome>) -> Option<String> {
    let cp = checkpoint?;
    if cp.saved_entries == 0 {
        return None;
    }
    Some(format!(
        "Checkpoint saved: {} entries ({})",
        cp.saved_entries,
        format_cache_bytes(cp.saved_bytes)
    ))
}

/// Return the headline and optional subtitle for the startup pipeline-preparation screen based on
/// the persistent `.spvcache` load outcome.
#[must_use]
pub fn startup_screen_headline(
    cache_load: Option<ShaderDiskCacheLoadOutcome>,
) -> (&'static str, Option<String>) {
    let Some(outcome) = cache_load else {
        return ("Preparing shaders…", None);
    };
    match outcome.status {
        ShaderDiskCacheLoadStatus::Loaded => {
            let sub = (outcome.loaded_compiled > 0)
                .then(|| format!("Loaded {} cached shaders", outcome.loaded_compiled));
            ("Preparing shaders…", sub)
        }
        ShaderDiskCacheLoadStatus::FingerprintMismatch => (
            "Rebuilding shader cache…",
            Some("Translator updated — refreshing cached shaders".to_string()),
        ),
        ShaderDiskCacheLoadStatus::Missing => (
            "Building shader cache…",
            Some("First launch — future startups will be faster".to_string()),
        ),
        ShaderDiskCacheLoadStatus::Corrupt
        | ShaderDiskCacheLoadStatus::VersionMismatch
        | ShaderDiskCacheLoadStatus::ChecksumMismatch
        | ShaderDiskCacheLoadStatus::Oversize
        | ShaderDiskCacheLoadStatus::ReadFailed => (
            "Rebuilding shader cache…",
            Some("Refreshing invalid shader cache".to_string()),
        ),
    }
}

/// Human-friendly stage badge label shown in the top-right of the startup splash card.
#[must_use]
fn startup_stage_badge(cache_load: Option<ShaderDiskCacheLoadOutcome>) -> &'static str {
    let Some(outcome) = cache_load else {
        return "Cache Warm";
    };
    match outcome.status {
        ShaderDiskCacheLoadStatus::Loaded => "Cache Warm",
        ShaderDiskCacheLoadStatus::Missing => "First Launch",
        ShaderDiskCacheLoadStatus::FingerprintMismatch
        | ShaderDiskCacheLoadStatus::Corrupt
        | ShaderDiskCacheLoadStatus::VersionMismatch
        | ShaderDiskCacheLoadStatus::ChecksumMismatch
        | ShaderDiskCacheLoadStatus::Oversize
        | ShaderDiskCacheLoadStatus::ReadFailed => "Cache Rebuild",
    }
}

/// Scope high-contrast dark `egui::Visuals` onto `ui` so checkboxes, sliders,
/// separators, and scrollbars stay crisp even when the launcher uses a Light theme.
fn apply_dark_overlay_visuals(ui: &mut egui::Ui, dark: &ThemePalette) {
    let mut v = Visuals::dark();
    v.dark_mode = true;
    v.override_text_color = Some(dark.text_primary);
    v.weak_text_color = Some(dark.text_muted);
    v.panel_fill = dark.bg_card;
    v.window_fill = dark.bg_card;
    v.window_stroke = Stroke::new(1.0, dark.border_subtle);
    v.faint_bg_color = dark.bg_inset;
    v.extreme_bg_color = dark.bg_input;
    v.text_edit_bg_color = Some(dark.bg_input);
    v.hyperlink_color = dark.accent_bright;
    v.warn_fg_color = dark.badge_warn_fg;
    v.error_fg_color = dark.danger;
    v.selection.bg_fill = dark.accent_soft_bg;
    v.selection.stroke = Stroke::new(1.0, dark.accent);
    v.slider_trailing_fill = true;

    v.widgets.noninteractive.bg_fill = dark.bg_card;
    v.widgets.noninteractive.weak_bg_fill = dark.bg_card;
    v.widgets.noninteractive.bg_stroke = Stroke::new(1.0, dark.border_hairline);
    v.widgets.noninteractive.fg_stroke = Stroke::new(1.0, dark.text_secondary);
    v.widgets.noninteractive.corner_radius = CornerRadius::same(6);

    v.widgets.inactive.bg_fill = dark.bg_card_elevated;
    v.widgets.inactive.weak_bg_fill = dark.bg_card_elevated;
    v.widgets.inactive.bg_stroke = Stroke::new(1.0, dark.border_subtle);
    v.widgets.inactive.fg_stroke = Stroke::new(1.0, dark.text_primary);
    v.widgets.inactive.corner_radius = CornerRadius::same(6);

    v.widgets.hovered.bg_fill = dark.bg_hover;
    v.widgets.hovered.weak_bg_fill = dark.bg_hover;
    v.widgets.hovered.bg_stroke = Stroke::new(1.0, dark.accent);
    v.widgets.hovered.fg_stroke = Stroke::new(1.2, dark.text_primary);
    v.widgets.hovered.corner_radius = CornerRadius::same(6);

    v.widgets.active.bg_fill = dark.accent_soft_bg;
    v.widgets.active.weak_bg_fill = dark.accent_soft_bg;
    v.widgets.active.bg_stroke = Stroke::new(1.5, dark.accent_bright);
    v.widgets.active.fg_stroke = Stroke::new(1.5, dark.accent_soft);
    v.widgets.active.corner_radius = CornerRadius::same(6);

    ui.style_mut().visuals = v;
}

/// Minimum idle duration before the startup screen displays a slow-shader notice.
pub const STARTUP_IDLE_NOTICE_AFTER: Duration = Duration::from_secs(3);

/// Modest animation repaint interval used while the startup progress screen is visible.
const STARTUP_SCREEN_REPAINT_INTERVAL: Duration = Duration::from_millis(66);

/// Stable minimum width for the in-game compilation pill so incrementing digits do not jitter.
const COMPILATION_PILL_MIN_WIDTH: f32 = 248.0;

/// Format a rolling guest-PSO throughput value for the startup screen (e.g. `42.5 PSOs/s`).
#[must_use]
pub fn format_psos_per_sec(rate: Option<f64>) -> Option<String> {
    let r = rate.filter(|v| v.is_finite() && *v > 0.0)?;
    Some(format!("{r:.1} PSOs/s"))
}

/// Format a compact throughput suffix for the active in-game compilation pill (e.g. `· 18.4/s`).
#[must_use]
pub fn format_pill_rate_suffix(rate: Option<f64>) -> Option<String> {
    let r = rate.filter(|v| v.is_finite() && *v > 0.0)?;
    Some(format!("· {r:.1}/s"))
}

/// Format the startup shader-lookup cache line with a true hit percentage
/// (`hits / (hits + misses)`) whenever at least one lookup has occurred.
///
/// Labelled explicitly as shader lookups so it is never confused with guest PSO counts.
#[must_use]
pub fn format_shader_cache_line(hits: u64, misses: u64) -> String {
    if hits == 0 && misses == 0 {
        return "Shader lookups: 0 hits".to_string();
    }
    let total = hits as f64 + misses as f64;
    let pct = ((hits as f64 / total) * 100.0).round().clamp(0.0, 100.0) as u64;
    if misses > 0 {
        format!("Shader lookups: {pct}% cached · {hits} hits · {misses} new")
    } else {
        format!("Shader lookups: {pct}% cached · {hits} hits")
    }
}

/// Format the subtle slow-compile sub-line shown on the startup screen once no pipeline/PSO
/// counter has ticked for at least [`STARTUP_IDLE_NOTICE_AFTER`].
#[must_use]
pub fn format_startup_idle_line(idle_for: Option<Duration>) -> Option<String> {
    let idle = idle_for?;
    if idle < STARTUP_IDLE_NOTICE_AFTER {
        return None;
    }
    Some(format!(
        "Compiling large shader… (idle {}s)",
        idle.as_secs()
    ))
}

/// Compute the normalized `(start, end)` span in `0.0..=1.0` for an indeterminate sweeping
/// activity bar at animation time `time_secs`.
#[must_use]
pub(crate) fn indeterminate_sweep_span(time_secs: f64, segment_fraction: f32) -> (f32, f32) {
    let seg = segment_fraction.clamp(0.05, 0.95);
    let t = if time_secs.is_finite() {
        time_secs
    } else {
        0.0
    };
    let phase = (0.5 - 0.5 * (t * 2.4).cos()) as f32;
    let start = phase * (1.0 - seg);
    (start, (start + seg).min(1.0))
}

/// Multiply a premultiplied egui [`Color32`] by an opacity factor clamped to `0.0..=1.0`.
#[must_use]
fn scale_color_alpha(color: Color32, alpha: f32) -> Color32 {
    color.gamma_multiply(alpha.clamp(0.0, 1.0))
}

/// Paint a slim activity bar with an explicit corner radius, either sweeping across `sweep_span`
/// (indeterminate) or filled solidly across the full track when `sweep_span` is `None`.
fn paint_activity_bar_with_radius(
    ui: &mut egui::Ui,
    width: f32,
    height: f32,
    radius: CornerRadius,
    track_color: Color32,
    fill_color: Color32,
    sweep_span: Option<(f32, f32)>,
) {
    let (rect, _resp) =
        ui.allocate_exact_size(Vec2::new(width.max(1.0), height.max(1.0)), Sense::hover());
    let painter = ui.painter();
    painter.rect_filled(rect, radius, track_color);
    let fill_rect = match sweep_span {
        Some((start, end)) => {
            let s = start.clamp(0.0, 1.0);
            let e = end.clamp(s, 1.0);
            Rect::from_min_max(
                Pos2::new(rect.left() + rect.width() * s, rect.top()),
                Pos2::new(rect.left() + rect.width() * e, rect.bottom()),
            )
        }
        None => rect,
    };
    if fill_rect.width() > 0.0 {
        painter.rect_filled(fill_rect, radius, fill_color);
    }
}

/// Paint a slim rounded activity bar, either sweeping across `sweep_span` (indeterminate)
/// or filled solidly across the full track when `sweep_span` is `None`.
fn paint_activity_bar(
    ui: &mut egui::Ui,
    width: f32,
    height: f32,
    track_color: Color32,
    fill_color: Color32,
    sweep_span: Option<(f32, f32)>,
) {
    let radius = CornerRadius::same(((height * 0.5).ceil() as u8).max(1));
    paint_activity_bar_with_radius(
        ui,
        width,
        height,
        radius,
        track_color,
        fill_color,
        sweep_span,
    );
}

/// Live progress snapshot displayed by [`render_startup_pipeline_screen`].
#[derive(Clone, Copy, Debug, Default)]
pub struct StartupPipelineProgress {
    pub elapsed: Duration,
    /// Guest PSOs prepared (translated and validated) this session; advances under deferral.
    pub psos_prepared: u64,
    /// Host graphics pipelines materialized (0 until first bind under deferral).
    pub host_gfx_pipelines: u64,
    /// Host compute pipelines materialized (0 until first bind under deferral).
    pub host_compute_pipelines: u64,
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub cache_load: Option<ShaderDiskCacheLoadOutcome>,
    pub checkpoint: Option<ShaderDiskCacheSaveOutcome>,
    /// Rolling guest-PSO preparation throughput (`PSOs/s`) over the recent sample window.
    pub psos_per_sec: Option<f64>,
    /// Elapsed time since the last pipeline/PSO counter tick, if any activity has occurred.
    pub idle_for: Option<Duration>,
}

/// Render the clean centered startup pipeline-preparation screen until the first non-black frame.
pub fn render_startup_pipeline_screen(
    ui: &mut egui::Ui,
    palette: &ThemePalette,
    progress: &StartupPipelineProgress,
) {
    // Request modest repaints only while the startup progress screen is visible.
    ui.ctx()
        .request_repaint_after(STARTUP_SCREEN_REPAINT_INTERVAL);

    let dark = palette.for_dark_overlay();
    apply_dark_overlay_visuals(ui, &dark);

    let avail = ui.available_size();
    let card_w = (avail.x - 32.0).clamp(320.0, 440.0);
    let height_id = egui::Id::unique("nyxia_startup_card_height");
    let prev_h = ui
        .ctx()
        .data(|d| d.get_temp::<f32>(height_id))
        .unwrap_or(280.0);
    let top_pad = ((avail.y - prev_h) * 0.5).max(16.0);
    let left_pad = ((avail.x - card_w) * 0.5).max(16.0);

    ui.add_space(top_pad);
    ui.horizontal(|ui| {
        ui.add_space(left_pad);
        let resp = render_startup_pipeline_card(ui, &dark, progress, card_w);
        ui.ctx()
            .data_mut(|d| d.insert_temp(height_id, resp.rect.height()));
    });
}

/// Render the 440px branded Concept B startup splash card inside `ui`.
pub(crate) fn render_startup_pipeline_card(
    ui: &mut egui::Ui,
    palette: &ThemePalette,
    progress: &StartupPipelineProgress,
    card_w: f32,
) -> egui::Response {
    let dark = palette.for_dark_overlay();
    let time_secs = ui.ctx().input(|i| i.time);
    let sweep = indeterminate_sweep_span(time_secs, 0.30);
    let bar_track = Color32::from_rgba_unmultiplied(255, 255, 255, 22);

    let (headline, subtitle) = startup_screen_headline(progress.cache_load);
    let stage_badge = startup_stage_badge(progress.cache_load);
    let checkpoint_line = format_checkpoint_line(progress.checkpoint);
    let pso_line = match format_psos_per_sec(progress.psos_per_sec) {
        Some(rate) => format!("{} · {rate}", format_psos_prepared(progress.psos_prepared)),
        None => format_psos_prepared(progress.psos_prepared),
    };
    let cache_line = format_shader_cache_line(progress.cache_hits, progress.cache_misses);
    let elapsed_line = format!("Elapsed: {}", format_elapsed_mm_ss(progress.elapsed));
    let host_line =
        format_host_pipeline_counts(progress.host_gfx_pipelines, progress.host_compute_pipelines);
    let idle_line = format_startup_idle_line(progress.idle_for);
    let inner_w = (card_w - 56.0).max(240.0);

    egui::Frame::NONE
        .fill(dark.bg_card)
        .stroke(Stroke::new(1.0, dark.border_subtle))
        .corner_radius(CornerRadius::same(12))
        .inner_margin(Margin::symmetric(28, 24))
        .show(ui, |ui| {
            ui.vertical(|ui| {
                ui.set_width(inner_w);
                ui.spacing_mut().item_spacing.y = 0.0;

                // Top brand row: NX hex badge + NYXIA + right-aligned stage pill.
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 8.0;
                    theme::paint_nx_badge(ui, 26.0, &dark);
                    ui.label(theme::text_body("NYXIA").strong().color(dark.text_primary));
                    ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                        let pill_border = dark.accent.lerp_to_gamma(dark.accent_soft_bg, 0.35);
                        egui::Frame::NONE
                            .fill(dark.accent_soft_bg)
                            .stroke(Stroke::new(1.0, pill_border))
                            .corner_radius(CornerRadius::same(10))
                            .inner_margin(Margin::symmetric(10, 3))
                            .show(ui, |ui| {
                                ui.label(
                                    theme::text_badge(stage_badge)
                                        .strong()
                                        .color(dark.accent_bright),
                                );
                            });
                    });
                });

                ui.add_space(16.0);
                ui.label(theme::text_display(headline).color(dark.text_primary));
                if let Some(sub) = subtitle {
                    ui.add_space(4.0);
                    ui.label(theme::text_body(sub).color(dark.text_secondary));
                }

                ui.add_space(16.0);
                ui.horizontal(|ui| {
                    ui.label(
                        theme::text_caption("Warming Vulkan pipelines").color(dark.text_muted),
                    );
                    ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                        ui.label(
                            theme::text_mono_value(&elapsed_line)
                                .strong()
                                .color(dark.text_primary),
                        );
                    });
                });
                ui.add_space(6.0);
                paint_activity_bar(ui, inner_w, 5.0, bar_track, dark.accent, Some(sweep));

                // Structured inset metric strip (prepared PSOs + shader lookup hit-rate).
                ui.add_space(16.0);
                egui::Frame::NONE
                    .fill(dark.bg_inset)
                    .stroke(Stroke::new(1.0, dark.border_hairline))
                    .corner_radius(CornerRadius::same(8))
                    .inner_margin(Margin::symmetric(14, 11))
                    .show(ui, |ui| {
                        let strip_w = (inner_w - 28.0).max(200.0);
                        ui.vertical(|ui| {
                            ui.set_width(strip_w);
                            ui.label(
                                theme::text_mono_emphasis(&pso_line).color(dark.accent_bright),
                            );
                            ui.add_space(7.0);
                            paint_hairline_divider(ui, strip_w, dark.border_hairline);
                            ui.add_space(7.0);
                            ui.label(
                                theme::text_mono_value(&cache_line).color(dark.text_secondary),
                            );
                        });
                    });

                // Quiet host-pipeline & optional checkpoint details (kept separate from prepared PSOs).
                ui.add_space(10.0);
                ui.label(theme::text_mono_caption(host_line).color(dark.text_muted));
                if let Some(cp_line) = checkpoint_line {
                    ui.add_space(4.0);
                    ui.label(theme::text_mono_caption(cp_line).color(dark.text_muted));
                }

                // Calm 3s slow-shader notice with pulsing dot at bottom.
                if let Some(idle_text) = idle_line {
                    ui.add_space(12.0);
                    paint_hairline_divider(ui, inner_w, dark.border_hairline);
                    ui.add_space(10.0);
                    let pulse = 0.55 + 0.45 * (0.5 + 0.5 * (time_secs * 4.5).sin()) as f32;
                    let dot_col = scale_color_alpha(dark.accent_bright, pulse);
                    let halo_col = scale_color_alpha(dark.accent_bright, pulse * 0.25);
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 7.0;
                        let (dot_rect, _) =
                            ui.allocate_exact_size(Vec2::splat(10.0), Sense::hover());
                        ui.painter().circle_filled(dot_rect.center(), 4.8, halo_col);
                        ui.painter().circle_filled(dot_rect.center(), 2.8, dot_col);
                        ui.label(theme::text_caption(idle_text).color(dark.text_secondary));
                    });
                }
            });
        })
        .response
}

fn paint_hairline_divider(ui: &mut egui::Ui, width: f32, color: Color32) {
    let (rect, _) = ui.allocate_exact_size(Vec2::new(width.max(1.0), 1.0), Sense::hover());
    ui.painter().line_segment(
        [
            Pos2::new(rect.left(), rect.center().y),
            Pos2::new(rect.right(), rect.center().y),
        ],
        Stroke::new(1.0, color),
    );
}

/// Render the full-window translucent `Shift+Tab` overlay and return user actions.
pub fn render_in_game_overlay(
    ctx: &egui::Context,
    palette: &ThemePalette,
    state: &mut OverlayState,
    params: &OverlayParams<'_>,
) -> OverlayAction {
    let mut action = OverlayAction::default();
    if !state.open {
        return action;
    }

    let dark = palette.for_dark_overlay();
    let screen = ctx.content_rect();
    Area::new(egui::Id::unique((
        "nyxia_overlay_backdrop",
        params.session_id,
    )))
    .order(Order::Middle)
    .fixed_pos(screen.min)
    .show(ctx, |ui| {
        let (rect, _resp) = ui.allocate_exact_size(screen.size(), Sense::click());
        ui.painter().rect_filled(
            rect,
            CornerRadius::ZERO,
            Color32::from_rgba_unmultiplied(6, 8, 12, 176),
        );
    });

    let panel_w = (screen.width() - 48.0).clamp(480.0, 660.0);
    let panel_h = (screen.height() - 48.0).clamp(320.0, 440.0);
    let inner_w = panel_w - 2.0;
    let header_h = 48.0;
    let footer_h = 34.0;
    let middle_h = (panel_h - 2.0 - header_h - 1.0 - footer_h - 1.0).max(160.0);
    let rail_w = 172.0;
    let content_w = (inner_w - rail_w).max(260.0);
    let panel_fill =
        Color32::from_rgba_unmultiplied(dark.bg_card.r(), dark.bg_card.g(), dark.bg_card.b(), 246);

    Area::new(egui::Id::unique(("nyxia_overlay_panel", params.session_id)))
        .order(Order::Foreground)
        .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
        .show(ctx, |ui| {
            apply_dark_overlay_visuals(ui, &dark);
            egui::Frame::NONE
                .fill(panel_fill)
                .stroke(Stroke::new(1.0, dark.border_subtle))
                .corner_radius(CornerRadius::same(12))
                .inner_margin(Margin::same(1))
                .show(ui, |ui| {
                    ui.set_min_size(Vec2::new(inner_w, panel_h - 2.0));
                    ui.set_max_size(Vec2::new(inner_w, panel_h - 2.0));
                    ui.spacing_mut().item_spacing = Vec2::ZERO;

                    // Zone 1 — Top Header (48px)
                    ui.allocate_ui_with_layout(
                        Vec2::new(inner_w, header_h),
                        egui::Layout::left_to_right(Align::Center),
                        |ui| {
                            ui.add_space(16.0);
                            ui.spacing_mut().item_spacing.x = 8.0;
                            theme::paint_nx_badge(ui, 24.0, &dark);
                            ui.label(
                                theme::text_section_title(params.title_name)
                                    .color(dark.text_primary),
                            );
                            ui.label(theme::text_caption("·").color(dark.text_muted));
                            let adapter_max_w = (inner_w - 300.0).max(80.0);
                            ui.add(
                                egui::Label::new(
                                    theme::text_caption(params.adapter_name).color(dark.text_muted),
                                )
                                .truncate(),
                            )
                            .on_hover_text(params.adapter_name);
                            let _ = adapter_max_w;

                            ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                                ui.add_space(14.0);
                                if overlay_resume_button(ui, &dark).clicked() {
                                    action.resume = true;
                                }
                            });
                        },
                    );
                    paint_hairline_divider(ui, inner_w, dark.border_hairline);

                    // Zone 2 — Middle Split Pane (Left 172px rail | Right content scroll pane)
                    ui.allocate_ui_with_layout(
                        Vec2::new(inner_w, middle_h),
                        egui::Layout::left_to_right(Align::Min),
                        |ui| {
                            ui.spacing_mut().item_spacing = Vec2::ZERO;

                            // Left 172px Category Rail
                            let rail_rect =
                                Rect::from_min_size(ui.cursor().min, Vec2::new(rail_w, middle_h));
                            ui.painter().rect_filled(
                                rail_rect,
                                CornerRadius::ZERO,
                                dark.bg_sidebar,
                            );
                            ui.painter().line_segment(
                                [
                                    Pos2::new(rail_rect.right() - 0.5, rail_rect.top()),
                                    Pos2::new(rail_rect.right() - 0.5, rail_rect.bottom()),
                                ],
                                Stroke::new(1.0, dark.border_hairline),
                            );

                            ui.allocate_ui_with_layout(
                                Vec2::new(rail_w, middle_h),
                                egui::Layout::top_down(Align::Min),
                                |ui| {
                                    egui::Frame::NONE
                                        .inner_margin(Margin::symmetric(10, 10))
                                        .show(ui, |ui| {
                                            ui.set_min_size(Vec2::new(
                                                rail_w - 20.0,
                                                middle_h - 20.0,
                                            ));
                                            ui.set_max_size(Vec2::new(
                                                rail_w - 20.0,
                                                middle_h - 20.0,
                                            ));
                                            ui.spacing_mut().item_spacing.y = 3.0;

                                            for (page, label) in [
                                                (OverlayPage::Menu, "Overview"),
                                                (OverlayPage::Display, "Display"),
                                                (OverlayPage::Graphics, "Graphics"),
                                                (OverlayPage::Audio, "Audio"),
                                                (OverlayPage::Controller, "Controller"),
                                                (OverlayPage::Performance, "Performance"),
                                            ] {
                                                if overlay_rail_item(
                                                    ui,
                                                    &dark,
                                                    page,
                                                    label,
                                                    state.page == page,
                                                )
                                                .clicked()
                                                {
                                                    state.page = page;
                                                }
                                            }

                                            // Bottom-pinned quiet Restart & danger Exit actions
                                            ui.with_layout(
                                                egui::Layout::bottom_up(Align::Min),
                                                |ui| {
                                                    ui.spacing_mut().item_spacing.y = 3.0;
                                                    if overlay_rail_action(
                                                        ui,
                                                        &dark,
                                                        RailActionIcon::Exit,
                                                        "Exit to Library",
                                                        true,
                                                    )
                                                    .clicked()
                                                    {
                                                        action.return_to_library = true;
                                                    }
                                                    if overlay_rail_action(
                                                        ui,
                                                        &dark,
                                                        RailActionIcon::Restart,
                                                        "Restart title",
                                                        false,
                                                    )
                                                    .clicked()
                                                    {
                                                        action.restart_title = true;
                                                    }
                                                    ui.add_space(5.0);
                                                    paint_hairline_divider(
                                                        ui,
                                                        rail_w - 20.0,
                                                        dark.border_hairline,
                                                    );
                                                },
                                            );
                                        });
                                },
                            );

                            // Right Content Pane
                            ui.allocate_ui_with_layout(
                                Vec2::new(content_w, middle_h),
                                egui::Layout::top_down(Align::Min),
                                |ui| {
                                    ui.set_min_size(Vec2::new(content_w, middle_h));
                                    ui.set_max_size(Vec2::new(content_w, middle_h));
                                    ScrollArea::vertical()
                                        .id_salt((
                                            "nyxia_overlay_scroll",
                                            params.session_id,
                                            state.page as u8,
                                        ))
                                        .auto_shrink([false, false])
                                        .show(ui, |ui| {
                                            egui::Frame::NONE
                                                .inner_margin(Margin::symmetric(18, 14))
                                                .show(ui, |ui| {
                                                    let pane_w = (content_w - 36.0).max(200.0);
                                                    ui.set_width(pane_w);
                                                    ui.spacing_mut().item_spacing =
                                                        Vec2::new(8.0, 8.0);
                                                    let section_kicker = match state.page {
                                                        OverlayPage::Menu => {
                                                            "OVERVIEW · QUICK CONTROLS"
                                                        }
                                                        OverlayPage::Display => "DISPLAY SETTINGS",
                                                        OverlayPage::Graphics => {
                                                            "GRAPHICS SETTINGS"
                                                        }
                                                        OverlayPage::Audio => "AUDIO SETTINGS",
                                                        OverlayPage::Controller => {
                                                            "CONTROLLER SETTINGS"
                                                        }
                                                        OverlayPage::Performance => {
                                                            "PERFORMANCE HUD"
                                                        }
                                                    };
                                                    ui.label(
                                                        theme::text_badge(section_kicker)
                                                            .strong()
                                                            .color(dark.text_muted),
                                                    );
                                                    ui.add_space(2.0);
                                                    match state.page {
                                                        OverlayPage::Menu => {
                                                            render_overview_page(
                                                                ui,
                                                                &dark,
                                                                params,
                                                                &mut action,
                                                            );
                                                        }
                                                        OverlayPage::Display => {
                                                            render_display_page(
                                                                ui,
                                                                &dark,
                                                                params,
                                                                &mut action,
                                                            );
                                                        }
                                                        OverlayPage::Graphics => {
                                                            render_graphics_page(
                                                                ui,
                                                                &dark,
                                                                params,
                                                                &mut action,
                                                            );
                                                        }
                                                        OverlayPage::Audio => {
                                                            render_audio_page(
                                                                ui,
                                                                &dark,
                                                                params,
                                                                &mut action,
                                                            );
                                                        }
                                                        OverlayPage::Controller => {
                                                            render_controller_page(
                                                                ui, &dark, params,
                                                            );
                                                        }
                                                        OverlayPage::Performance => {
                                                            render_performance_page(
                                                                ui,
                                                                &dark,
                                                                params,
                                                                &mut action,
                                                            );
                                                        }
                                                    }
                                                });
                                        });
                                },
                            );
                        },
                    );

                    paint_hairline_divider(ui, inner_w, dark.border_hairline);

                    // Zone 3 — Bottom Hotkey Legend Strip (34px)
                    let footer_rect =
                        Rect::from_min_size(ui.cursor().min, Vec2::new(inner_w, footer_h));
                    ui.painter().rect_filled(
                        footer_rect,
                        CornerRadius {
                            nw: 0,
                            ne: 0,
                            sw: 11,
                            se: 11,
                        },
                        dark.bg_sidebar,
                    );
                    let footer_w_id =
                        egui::Id::unique(("nyxia_overlay_footer_w", params.session_id));
                    let prev_footer_w = ui
                        .ctx()
                        .data(|d| d.get_temp::<f32>(footer_w_id))
                        .unwrap_or(462.0);
                    let footer_pad = ((inner_w - prev_footer_w) * 0.5).max(12.0);
                    ui.allocate_ui_with_layout(
                        Vec2::new(inner_w, footer_h),
                        egui::Layout::left_to_right(Align::Center),
                        |ui| {
                            ui.add_space(footer_pad);
                            let row_resp = ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 6.0;
                                paint_keycap(ui, "Esc", &dark);
                                ui.label(theme::text_badge("/").color(dark.text_muted));
                                paint_keycap(ui, "Shift+Tab", &dark);
                                ui.label(theme::text_caption("Resume").color(dark.text_secondary));
                                ui.label(theme::text_caption("·").color(dark.text_muted));
                                paint_keycap(ui, "F3", &dark);
                                ui.label(
                                    theme::text_caption("Cycle HUD").color(dark.text_secondary),
                                );
                                ui.label(theme::text_caption("·").color(dark.text_muted));
                                paint_keycap(ui, "F11", &dark);
                                ui.label(
                                    theme::text_caption("Fullscreen").color(dark.text_secondary),
                                );
                                ui.label(theme::text_caption("·").color(dark.text_muted));
                                paint_keycap(ui, "F12", &dark);
                                ui.label(
                                    theme::text_caption("Screenshot").color(dark.text_secondary),
                                );
                            });
                            ui.ctx().data_mut(|d| {
                                d.insert_temp(footer_w_id, row_resp.response.rect.width())
                            });
                        },
                    );
                });
        });

    action
}

#[derive(Debug, Clone, Copy)]
enum RailActionIcon {
    Restart,
    Exit,
}

fn overlay_rail_item(
    ui: &mut egui::Ui,
    dark: &ThemePalette,
    page: OverlayPage,
    label: &str,
    selected: bool,
) -> egui::Response {
    let desired = Vec2::new(ui.available_width(), 30.0);
    let (rect, mut resp) = ui.allocate_exact_size(desired, Sense::click());

    if ui.is_rect_visible(rect) {
        let hovered = resp.hovered();
        let pressed = resp.is_pointer_button_down_on();
        let deterministic = ui.style().animation_time == 0.0;
        let t = if deterministic {
            0.0
        } else {
            ui.ctx().animate_bool_with_time(resp.id, hovered, 0.14)
        };

        let fill = if selected {
            dark.bg_card_elevated
        } else if pressed {
            dark.bg_hover
        } else {
            Color32::TRANSPARENT.lerp_to_gamma(dark.bg_hover, t)
        };
        let stroke = if selected {
            Stroke::new(1.0, dark.border_subtle)
        } else {
            Stroke::NONE
        };

        let painter = ui.painter();
        painter.rect(
            rect,
            CornerRadius::same(7),
            fill,
            stroke,
            egui::StrokeKind::Inside,
        );

        // 3px inset left accent pill bar when active.
        if selected {
            let bar = Rect::from_min_size(
                Pos2::new(rect.left() + 3.0, rect.center().y - 8.0),
                Vec2::new(3.0, 16.0),
            );
            painter.rect_filled(bar, CornerRadius::same(2), dark.accent);
        }

        let icon_rect = Rect::from_center_size(
            Pos2::new(rect.left() + 19.0, rect.center().y),
            Vec2::splat(13.0),
        );
        let icon_col = if selected {
            dark.accent_bright
        } else {
            dark.text_muted.lerp_to_gamma(dark.text_secondary, t)
        };
        paint_overlay_page_icon(painter, icon_rect, page, icon_col);

        let text_col = if selected {
            dark.text_primary
        } else {
            dark.text_secondary.lerp_to_gamma(dark.text_primary, t)
        };
        let rt = if selected {
            theme::text_body(label).strong().color(text_col)
        } else {
            theme::text_body(label).color(text_col)
        };
        let galley = egui::WidgetText::from(rt).into_galley(
            ui,
            Some(egui::TextWrapMode::Extend),
            f32::INFINITY,
            egui::TextStyle::Body,
        );
        let text_pos = Pos2::new(rect.left() + 33.0, rect.center().y - galley.size().y * 0.5);
        painter.galley(text_pos, galley, text_col);
    }

    if resp.hovered() {
        resp = resp.on_hover_cursor(egui::CursorIcon::PointingHand);
    }
    resp
}

fn overlay_rail_action(
    ui: &mut egui::Ui,
    dark: &ThemePalette,
    icon: RailActionIcon,
    label: &str,
    danger: bool,
) -> egui::Response {
    let desired = Vec2::new(ui.available_width(), 28.0);
    let (rect, mut resp) = ui.allocate_exact_size(desired, Sense::click());

    if ui.is_rect_visible(rect) {
        let hovered = resp.hovered();
        let pressed = resp.is_pointer_button_down_on();
        let deterministic = ui.style().animation_time == 0.0;
        let t = if deterministic {
            0.0
        } else {
            ui.ctx().animate_bool_with_time(resp.id, hovered, 0.14)
        };

        let hover_fill = if danger {
            dark.badge_err_bg
        } else {
            dark.bg_hover
        };
        let fill = if pressed {
            hover_fill
        } else {
            Color32::TRANSPARENT.lerp_to_gamma(hover_fill, t)
        };
        let fg = if danger {
            dark.danger
        } else {
            dark.text_secondary.lerp_to_gamma(dark.text_primary, t)
        };
        let painter = ui.painter();
        painter.rect_filled(rect, CornerRadius::same(6), fill);

        let icon_rect = Rect::from_center_size(
            Pos2::new(rect.left() + 18.0, rect.center().y),
            Vec2::splat(12.0),
        );
        paint_rail_action_icon(painter, icon_rect, icon, fg);

        let galley = egui::WidgetText::from(theme::text_caption(label).color(fg)).into_galley(
            ui,
            Some(egui::TextWrapMode::Extend),
            f32::INFINITY,
            egui::TextStyle::Body,
        );
        let text_pos = Pos2::new(rect.left() + 31.0, rect.center().y - galley.size().y * 0.5);
        painter.galley(text_pos, galley, fg);
    }

    if resp.hovered() {
        resp = resp.on_hover_cursor(egui::CursorIcon::PointingHand);
    }
    resp
}

fn paint_overlay_page_icon(painter: &Painter, rect: Rect, page: OverlayPage, color: Color32) {
    let stroke = Stroke::new(1.2, color);
    match page {
        OverlayPage::Menu => {
            // 2x2 crisp rounded-square grid.
            let gap = 2.0;
            let cell = (rect.width() - gap) * 0.5;
            let r = CornerRadius::same(1);
            for row in 0..2 {
                for col in 0..2 {
                    let pos = Pos2::new(
                        rect.left() + (col as f32) * (cell + gap),
                        rect.top() + (row as f32) * (cell + gap),
                    );
                    painter.rect_stroke(
                        Rect::from_min_size(pos, Vec2::splat(cell)),
                        r,
                        stroke,
                        egui::StrokeKind::Inside,
                    );
                }
            }
        }
        OverlayPage::Display => {
            // Monitor bezel + stand + base.
            let screen_r = Rect::from_min_max(
                Pos2::new(rect.left(), rect.top() + 0.5),
                Pos2::new(rect.right(), rect.bottom() - 3.5),
            );
            painter.rect_stroke(
                screen_r,
                CornerRadius::same(2),
                stroke,
                egui::StrokeKind::Inside,
            );
            let cx = rect.center().x;
            painter.line_segment(
                [
                    Pos2::new(cx, screen_r.bottom()),
                    Pos2::new(cx, rect.bottom() - 1.0),
                ],
                stroke,
            );
            painter.line_segment(
                [
                    Pos2::new(cx - 3.2, rect.bottom() - 0.8),
                    Pos2::new(cx + 3.2, rect.bottom() - 0.8),
                ],
                stroke,
            );
        }
        OverlayPage::Graphics => {
            // Stacked layers diamond + two chevrons.
            let cx = rect.center().x;
            let dx = rect.width() * 0.48;
            let top_y = rect.top() + 0.8;
            let mid_y = rect.top() + 4.3;
            let bot_y = rect.top() + 7.6;
            painter.add(egui::Shape::closed_line(
                vec![
                    Pos2::new(cx, top_y),
                    Pos2::new(cx + dx, mid_y),
                    Pos2::new(cx, bot_y),
                    Pos2::new(cx - dx, mid_y),
                ],
                stroke,
            ));
            for offset in [2.6_f32, 5.1_f32] {
                painter.add(egui::Shape::line(
                    vec![
                        Pos2::new(cx - dx, mid_y + offset),
                        Pos2::new(cx, bot_y + offset),
                        Pos2::new(cx + dx, mid_y + offset),
                    ],
                    Stroke::new(1.1, color),
                ));
            }
        }
        OverlayPage::Audio => {
            paint_speaker_icon(painter, rect, color, false);
        }
        OverlayPage::Controller => {
            // Gamepad capsule + D-pad + face button dots.
            let body = Rect::from_center_size(rect.center(), Vec2::new(rect.width(), 8.6));
            painter.rect_stroke(
                body,
                CornerRadius::same(4),
                stroke,
                egui::StrokeKind::Inside,
            );
            let dl = Pos2::new(body.left() + 3.4, body.center().y);
            let d_stroke = Stroke::new(1.1, color);
            painter.line_segment(
                [dl + Vec2::new(-1.6, 0.0), dl + Vec2::new(1.6, 0.0)],
                d_stroke,
            );
            painter.line_segment(
                [dl + Vec2::new(0.0, -1.6), dl + Vec2::new(0.0, 1.6)],
                d_stroke,
            );
            let rb = Pos2::new(body.right() - 3.6, body.center().y);
            painter.circle_filled(rb + Vec2::new(-1.1, 0.9), 0.95, color);
            painter.circle_filled(rb + Vec2::new(1.1, -0.9), 0.95, color);
        }
        OverlayPage::Performance => {
            // Crisp ascending sparkline / pulse polyline.
            let l = rect.left() + 0.5;
            let w = rect.width() - 1.0;
            let b = rect.bottom() - 1.5;
            let h = rect.height() - 3.0;
            let pts = vec![
                Pos2::new(l, b - h * 0.25),
                Pos2::new(l + w * 0.28, b - h * 0.65),
                Pos2::new(l + w * 0.52, b - h * 0.35),
                Pos2::new(l + w * 0.78, b - h * 0.92),
                Pos2::new(l + w, b - h * 0.55),
            ];
            painter.add(egui::Shape::line(pts, Stroke::new(1.3, color)));
        }
    }
}

fn paint_speaker_icon(painter: &Painter, rect: Rect, color: Color32, muted: bool) {
    let stroke = Stroke::new(1.15, color);
    let cy = rect.center().y;
    let l = rect.left() + 0.8;
    let body = vec![
        Pos2::new(l, cy - 2.0),
        Pos2::new(l + 2.5, cy - 2.0),
        Pos2::new(l + 5.4, cy - 4.4),
        Pos2::new(l + 5.4, cy + 4.4),
        Pos2::new(l + 2.5, cy + 2.0),
        Pos2::new(l, cy + 2.0),
    ];
    painter.add(egui::Shape::closed_line(body, stroke));
    if muted {
        let x0 = l + 7.4;
        let x1 = rect.right() - 0.6;
        painter.line_segment([Pos2::new(x0, cy - 2.4), Pos2::new(x1, cy + 2.4)], stroke);
        painter.line_segment([Pos2::new(x1, cy - 2.4), Pos2::new(x0, cy + 2.4)], stroke);
    } else {
        let ax = l + 7.6;
        painter.add(egui::Shape::line(
            vec![
                Pos2::new(ax, cy - 2.4),
                Pos2::new(ax + 1.1, cy),
                Pos2::new(ax, cy + 2.4),
            ],
            Stroke::new(1.1, color),
        ));
        let bx = l + 9.8;
        painter.add(egui::Shape::line(
            vec![
                Pos2::new(bx, cy - 3.8),
                Pos2::new(bx + 1.4, cy),
                Pos2::new(bx, cy + 3.8),
            ],
            Stroke::new(1.1, color),
        ));
    }
}

fn paint_rail_action_icon(painter: &Painter, rect: Rect, icon: RailActionIcon, color: Color32) {
    let stroke = Stroke::new(1.15, color);
    let c = rect.center();
    match icon {
        RailActionIcon::Restart => {
            let r = rect.width() * 0.40;
            let steps = 12;
            let start = -0.35_f32;
            let span = TAU * 0.76;
            let pts: Vec<Pos2> = (0..=steps)
                .map(|i| {
                    let ang = start + span * (i as f32 / steps as f32);
                    Pos2::new(c.x + r * ang.cos(), c.y + r * ang.sin())
                })
                .collect();
            let tip = *pts.first().unwrap_or(&c);
            painter.add(egui::Shape::line(pts, stroke));
            painter.line_segment([tip, tip + Vec2::new(-2.8, -0.4)], stroke);
            painter.line_segment([tip, tip + Vec2::new(-0.4, -2.8)], stroke);
        }
        RailActionIcon::Exit => {
            let l = rect.left() + 1.0;
            let mid = c.x - 0.5;
            let t = rect.top() + 1.5;
            let b = rect.bottom() - 1.5;
            painter.add(egui::Shape::line(
                vec![
                    Pos2::new(mid, t),
                    Pos2::new(l, t),
                    Pos2::new(l, b),
                    Pos2::new(mid, b),
                ],
                stroke,
            ));
            let r = rect.right() - 0.8;
            painter.line_segment([Pos2::new(l + 3.2, c.y), Pos2::new(r, c.y)], stroke);
            painter.line_segment([Pos2::new(r - 2.5, c.y - 2.3), Pos2::new(r, c.y)], stroke);
            painter.line_segment([Pos2::new(r - 2.5, c.y + 2.3), Pos2::new(r, c.y)], stroke);
        }
    }
}

/// Solid primary Resume button with a crisp procedural vector play triangle
/// (zero missing-glyph boxes across bundled fonts).
fn overlay_resume_button(ui: &mut egui::Ui, dark: &ThemePalette) -> egui::Response {
    let desired = Vec2::new(98.0, 30.0);
    let (rect, mut resp) = ui.allocate_exact_size(desired, Sense::click());
    if ui.is_rect_visible(rect) {
        let hovered = resp.hovered();
        let pressed = resp.is_pointer_button_down_on();
        let deterministic = ui.style().animation_time == 0.0;
        let t = if deterministic {
            0.0
        } else {
            ui.ctx().animate_bool_with_time(resp.id, hovered, 0.14)
        };
        let fill = if pressed {
            dark.accent.lerp_to_gamma(dark.bg_canvas, 0.16)
        } else {
            dark.accent.lerp_to_gamma(dark.accent_hover, t)
        };
        let fg = dark.accent_text;
        let painter = ui.painter();
        painter.rect_filled(rect, CornerRadius::same(7), fill);

        let galley = egui::WidgetText::from(theme::text_button("Resume").strong().color(fg))
            .into_galley(
                ui,
                Some(egui::TextWrapMode::Extend),
                f32::INFINITY,
                egui::TextStyle::Button,
            );
        let tri_w = 7.0;
        let tri_h = 8.4;
        let gap = 6.0;
        let group_w = tri_w + gap + galley.size().x;
        let start_x = rect.center().x - group_w * 0.5;
        let cy = rect.center().y;
        painter.add(egui::Shape::convex_polygon(
            vec![
                Pos2::new(start_x, cy - tri_h * 0.5),
                Pos2::new(start_x + tri_w, cy),
                Pos2::new(start_x, cy + tri_h * 0.5),
            ],
            fg,
            Stroke::NONE,
        ));
        let text_pos = Pos2::new(start_x + tri_w + gap, cy - galley.size().y * 0.5);
        painter.galley(text_pos, galley, fg);
    }
    if resp.hovered() {
        resp = resp.on_hover_cursor(egui::CursorIcon::PointingHand);
    }
    resp
}

fn overlay_segmented_choice<T: Copy + PartialEq>(
    ui: &mut egui::Ui,
    dark: &ThemePalette,
    options: &[(T, &str, &str)],
    current: T,
) -> Option<T> {
    let is_rtl = ui.layout().main_dir() == egui::Direction::RightToLeft;
    let mut picked = None;
    theme::segmented_frame(dark).show(ui, |ui| {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 2.0;
            let mut render_item = |&(val, label, tooltip): &(T, &str, &str)| {
                let selected = current == val;
                let mut resp = ui.add(overlay_segment_button(label, selected, dark));
                if !tooltip.is_empty() && tooltip != label {
                    resp = resp.on_hover_text(tooltip);
                }
                if resp.clicked() && !selected {
                    picked = Some(val);
                }
            };
            if is_rtl {
                for item in options.iter().rev() {
                    render_item(item);
                }
            } else {
                for item in options {
                    render_item(item);
                }
            }
        });
    });
    picked
}

fn paint_keycap(ui: &mut egui::Ui, label: &str, dark: &ThemePalette) {
    egui::Frame::NONE
        .fill(dark.bg_inset)
        .stroke(Stroke::new(1.0, dark.border_subtle))
        .corner_radius(CornerRadius::same(4))
        .inner_margin(Margin::symmetric(5, 1))
        .show(ui, |ui| {
            ui.label(theme::text_mono_caption(label).color(dark.text_primary));
        });
}

fn overlay_segment_button<'a>(
    label: &'a str,
    selected: bool,
    dark: &'a ThemePalette,
) -> AnimatedButton<'a> {
    let variant = if selected {
        ButtonVariant::Custom {
            fill: dark.accent_soft_bg,
            hover_fill: dark.accent_soft_bg.lerp_to_gamma(dark.accent, 0.18),
            active_fill: dark.accent_soft_bg,
            text: dark.accent_soft,
            hover_text: dark.accent_soft,
            border: dark.accent,
            hover_border: dark.accent_bright,
            base_stroke: 1.0,
        }
    } else {
        ButtonVariant::Segment { selected: false }
    };
    AnimatedButton::new(theme::text_caption(label).strong(), variant, dark).small()
}

fn overlay_group_card(
    ui: &mut egui::Ui,
    dark: &ThemePalette,
    add_contents: impl FnOnce(&mut egui::Ui),
) {
    let card_w = ui.available_width();
    egui::Frame::NONE
        .fill(dark.bg_inset)
        .stroke(Stroke::new(1.0, dark.border_hairline))
        .corner_radius(CornerRadius::same(9))
        .inner_margin(Margin::symmetric(14, 10))
        .show(ui, |ui| {
            ui.set_width((card_w - 28.0).max(180.0));
            ui.spacing_mut().item_spacing = Vec2::new(8.0, 0.0);
            add_contents(ui);
        });
}

fn overlay_row_divider(ui: &mut egui::Ui, dark: &ThemePalette) {
    ui.add_space(9.0);
    paint_hairline_divider(ui, ui.available_width(), dark.border_hairline);
    ui.add_space(9.0);
}

fn overlay_setting_row(
    ui: &mut egui::Ui,
    dark: &ThemePalette,
    title: &str,
    subtitle: &str,
    right_control: impl FnOnce(&mut egui::Ui),
) {
    ui.horizontal(|ui| {
        ui.vertical(|ui| {
            ui.spacing_mut().item_spacing.y = 1.0;
            ui.label(theme::text_body(title).strong().color(dark.text_primary));
            if !subtitle.is_empty() {
                ui.label(theme::text_caption(subtitle).color(dark.text_muted));
            }
        });
        ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
            right_control(ui);
        });
    });
}

fn overlay_toggle_row(
    ui: &mut egui::Ui,
    dark: &ThemePalette,
    title: &str,
    subtitle: &str,
    value: bool,
) -> bool {
    let mut state = value;
    let mut changed = false;
    overlay_setting_row(ui, dark, title, subtitle, |ui| {
        if theme::toggle_switch(ui, &mut state, dark).changed() {
            changed = true;
        }
    });
    changed
}

fn accent_slider(
    ui: &mut egui::Ui,
    dark: &ThemePalette,
    width: f32,
    value: &mut f32,
    range: std::ops::RangeInclusive<f32>,
) -> egui::Response {
    ui.scope(|ui| {
        ui.style_mut().spacing.slider_width = width;
        ui.style_mut().visuals.selection.bg_fill = dark.accent;
        ui.style_mut().visuals.selection.stroke = Stroke::new(1.0, dark.accent_bright);
        ui.style_mut().visuals.widgets.inactive.bg_fill = dark.bg_card_elevated;
        ui.style_mut().visuals.widgets.inactive.fg_stroke = Stroke::new(1.5, dark.text_primary);
        ui.style_mut().visuals.widgets.hovered.bg_fill = dark.bg_hover;
        ui.style_mut().visuals.widgets.hovered.fg_stroke = Stroke::new(1.8, Color32::WHITE);
        ui.style_mut().visuals.widgets.active.bg_fill = dark.accent_soft_bg;
        ui.style_mut().visuals.widgets.active.fg_stroke = Stroke::new(2.0, dark.accent_bright);
        ui.add(egui::Slider::new(value, range).show_value(false))
    })
    .inner
}

fn render_overview_page(
    ui: &mut egui::Ui,
    dark: &ThemePalette,
    params: &OverlayParams<'_>,
    action: &mut OverlayAction,
) {
    overlay_group_card(ui, dark, |ui| {
        // 1. Frame Cap
        overlay_setting_row(
            ui,
            dark,
            "Frame Cap",
            "Host swapchain pacing target",
            |ui| {
                const CAPS: [(FrameCapMode, &str, &str); 3] = [
                    (FrameCapMode::Uncapped, "Uncapped", "Uncapped"),
                    (FrameCapMode::Fps60, "60", "60 FPS"),
                    (FrameCapMode::Fps120, "120", "120 FPS"),
                ];
                if let Some(cap) = overlay_segmented_choice(ui, dark, &CAPS, params.frame_cap_mode)
                {
                    action.new_frame_cap = Some(cap);
                }
            },
        );

        overlay_row_divider(ui, dark);

        // 2. Performance HUD
        overlay_setting_row(
            ui,
            dark,
            "Performance HUD",
            "On-screen telemetry tier (F3)",
            |ui| {
                const TIERS: [(PerfOverlayLevel, &str, &str); 4] = [
                    (PerfOverlayLevel::Off, "Off", "Off"),
                    (PerfOverlayLevel::Minimal, "Min", "Minimal"),
                    (PerfOverlayLevel::Detailed, "Det", "Detailed"),
                    (PerfOverlayLevel::Developer, "Dev", "Developer"),
                ];
                if let Some(tier) = overlay_segmented_choice(ui, dark, &TIERS, params.perf_level) {
                    action.new_perf_level = Some(tier);
                }
            },
        );

        overlay_row_divider(ui, dark);

        // 3. Master Volume + Mute toggle
        let mut vol_pct = (params.audio_volume * 100.0).round().clamp(0.0, 100.0);
        overlay_setting_row(ui, dark, "Master Volume", "Host audio output mix", |ui| {
            ui.spacing_mut().item_spacing.x = 8.0;
            let vol_text = if params.audio_muted {
                "Muted".to_string()
            } else {
                format!("{vol_pct:.0}%")
            };
            let vol_col = if params.audio_muted {
                dark.text_muted
            } else {
                dark.text_primary
            };
            ui.add_sized(
                Vec2::new(38.0, 18.0),
                egui::Label::new(theme::text_mono_value(vol_text).strong().color(vol_col)),
            );
            if accent_slider(ui, dark, 118.0, &mut vol_pct, 0.0..=100.0).changed() {
                action.new_audio_volume = Some((vol_pct / 100.0).clamp(0.0, 1.0));
            }
            let (mute_rect, mut mute_resp) =
                ui.allocate_exact_size(Vec2::splat(22.0), Sense::click());
            if ui.is_rect_visible(mute_rect) {
                let fill = if params.audio_muted {
                    dark.badge_err_bg
                } else if mute_resp.hovered() {
                    dark.bg_hover
                } else {
                    dark.bg_card_elevated
                };
                let fg = if params.audio_muted {
                    dark.danger
                } else {
                    dark.text_secondary
                };
                ui.painter().rect(
                    mute_rect,
                    CornerRadius::same(5),
                    fill,
                    Stroke::new(1.0, dark.border_subtle),
                    egui::StrokeKind::Inside,
                );
                let icon_rect = Rect::from_center_size(mute_rect.center(), Vec2::splat(12.0));
                paint_speaker_icon(ui.painter(), icon_rect, fg, params.audio_muted);
            }
            if mute_resp.hovered() {
                mute_resp = mute_resp.on_hover_cursor(egui::CursorIcon::PointingHand);
            }
            if mute_resp
                .on_hover_text(if params.audio_muted {
                    "Unmute host audio"
                } else {
                    "Mute host audio"
                })
                .clicked()
            {
                action.new_audio_muted = Some(!params.audio_muted);
            }
        });

        overlay_row_divider(ui, dark);

        // 4. Borderless Fullscreen
        if overlay_toggle_row(
            ui,
            dark,
            "Borderless Fullscreen",
            "Instant exclusive-free presentation (F11)",
            params.fullscreen,
        ) {
            action.toggle_fullscreen = true;
        }

        overlay_row_divider(ui, dark);

        // 5. Take Screenshot (F12)
        overlay_setting_row(
            ui,
            dark,
            "Take Screenshot (F12)",
            "Save lossless PNG capture",
            |ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                paint_keycap(ui, "F12", dark);
                if ui
                    .add(theme::animated_button("Capture", dark).small())
                    .clicked()
                {
                    action.take_screenshot = true;
                }
            },
        );

        // 6. Emulation pause row (only when supported by the active session)
        if params.can_pause {
            overlay_row_divider(ui, dark);
            let pause_label = if params.is_paused {
                "Resume emulation"
            } else {
                "Pause emulation"
            };
            let pause_sub = if params.is_paused {
                "Guest execution is currently paused"
            } else {
                "Temporarily halt guest execution"
            };
            overlay_setting_row(ui, dark, "Emulation State", pause_sub, |ui| {
                if ui
                    .add(theme::animated_button(pause_label, dark).small())
                    .clicked()
                {
                    action.toggle_pause = true;
                }
            });
        }
    });
}

fn render_display_page(
    ui: &mut egui::Ui,
    dark: &ThemePalette,
    params: &OverlayParams<'_>,
    action: &mut OverlayAction,
) {
    overlay_group_card(ui, dark, |ui| {
        if overlay_toggle_row(
            ui,
            dark,
            "Borderless fullscreen",
            "Toggle fullscreen presentation (Alt+Enter / F11)",
            params.fullscreen,
        ) {
            action.toggle_fullscreen = true;
        }

        overlay_row_divider(ui, dark);

        if overlay_toggle_row(
            ui,
            dark,
            "Preserve guest aspect ratio",
            "Letterbox viewport to match guest proportions",
            params.preserve_aspect_ratio,
        ) {
            action.toggle_preserve_aspect = true;
        }

        overlay_row_divider(ui, dark);

        if overlay_toggle_row(
            ui,
            dark,
            "Always on top",
            "Keep the pop-out game window above other windows",
            params.always_on_top,
        ) {
            action.toggle_always_on_top = true;
        }

        overlay_row_divider(ui, dark);

        if overlay_toggle_row(
            ui,
            dark,
            "Native Vulkan presentation",
            "Zero-readback Vulkan swapchain presentation on Windows",
            params.native_vulkan_present_enabled,
        ) {
            action.toggle_native_vulkan_present = true;
        }
        ui.add_space(4.0);
        let status_col = if params.native_present_status.is_native_active() {
            dark.badge_ok_fg
        } else {
            dark.text_muted
        };
        ui.label(
            theme::text_caption(format!(
                "Presentation status: {}",
                params.native_present_status.label()
            ))
            .color(status_col),
        );

        overlay_row_divider(ui, dark);

        if overlay_toggle_row(
            ui,
            dark,
            "Shader compilation indicator",
            "Show subtle bottom-left pill while shaders compile",
            params.show_compilation_indicator,
        ) {
            action.toggle_compilation_indicator = true;
        }
    });

    ui.add_space(10.0);
    ui.label(
        theme::text_badge("MOUSE CAPTURE")
            .strong()
            .color(dark.text_muted),
    );
    ui.add_space(2.0);

    overlay_group_card(ui, dark, |ui| {
        let cap_status = if params.mouse_captured {
            "Active (Shift+Tab always releases)"
        } else if params.mouse_capture_enabled {
            "Armed — click game surface to capture"
        } else {
            "Disabled"
        };
        if overlay_toggle_row(
            ui,
            dark,
            "Capture cursor when focused",
            cap_status,
            params.mouse_capture_enabled,
        ) {
            action.toggle_mouse_capture = true;
        }

        overlay_row_divider(ui, dark);

        overlay_setting_row(
            ui,
            dark,
            "Release shortcut",
            "Hotkey to release captured cursor",
            |ui| {
                let shortcuts: Vec<_> = MouseReleaseShortcut::ALL
                    .into_iter()
                    .map(|sc| (sc, sc.label(), sc.label()))
                    .collect();
                if let Some(sc) =
                    overlay_segmented_choice(ui, dark, &shortcuts, params.mouse_release_shortcut)
                {
                    action.new_mouse_release_shortcut = Some(sc);
                }
            },
        );
    });
}

fn render_graphics_page(
    ui: &mut egui::Ui,
    dark: &ThemePalette,
    params: &OverlayParams<'_>,
    action: &mut OverlayAction,
) {
    overlay_group_card(ui, dark, |ui| {
        overlay_setting_row(
            ui,
            dark,
            "Frame pacing",
            "Host deadline frame-rate cap",
            |ui| {
                let caps: Vec<_> = FrameCapMode::ALL
                    .into_iter()
                    .map(|cap| (cap, cap.label(), cap.label()))
                    .collect();
                if let Some(cap) = overlay_segmented_choice(ui, dark, &caps, params.frame_cap_mode)
                {
                    action.new_frame_cap = Some(cap);
                }
            },
        );

        overlay_row_divider(ui, dark);

        ui.label(
            theme::text_body("Upscaling backend")
                .strong()
                .color(dark.text_primary),
        );
        ui.add_space(6.0);
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(6.0, 6.0);
            for backend in UpscalerBackend::ALL {
                let selected = params.upscaler_backend == backend;
                let btn = theme::animated_pill_button(backend.label(), selected, dark).small();
                if ui.add(btn).clicked() && !selected {
                    action.new_upscaler_backend = Some(backend);
                }
            }
        });

        overlay_row_divider(ui, dark);

        ui.label(
            theme::text_body("Upscaling quality")
                .strong()
                .color(dark.text_primary),
        );
        ui.add_space(2.0);
        ui.label(theme::text_caption("Internal render-resolution preset").color(dark.text_muted));
        ui.add_space(6.0);
        let qualities: Vec<_> = UpscalerQuality::ALL
            .into_iter()
            .map(|q| (q, q.label(), q.label()))
            .collect();
        if let Some(q) = overlay_segmented_choice(ui, dark, &qualities, params.upscaler_quality) {
            action.new_upscaler_quality = Some(q);
        }

        overlay_row_divider(ui, dark);

        let mut sharp = params.upscaler_sharpness;
        overlay_setting_row(
            ui,
            dark,
            "Sharpness",
            "Contrast-preserving post-upscale sharpen",
            |ui| {
                ui.spacing_mut().item_spacing.x = 8.0;
                ui.add_sized(
                    Vec2::new(36.0, 18.0),
                    egui::Label::new(
                        theme::text_mono_value(format!("{:.0}%", sharp * 100.0))
                            .strong()
                            .color(dark.text_primary),
                    ),
                );
                if accent_slider(ui, dark, 132.0, &mut sharp, 0.0..=1.0).changed() {
                    action.new_upscaler_sharpness = Some(sharp);
                }
            },
        );
    });

    if let Some(active_page) = params.bench_active_page {
        ui.add_space(10.0);
        ui.label(
            theme::text_badge("CAPABILITY BENCH")
                .strong()
                .color(dark.text_muted),
        );
        ui.add_space(2.0);
        overlay_group_card(ui, dark, |ui| {
            ui.label(
                theme::text_body(active_page.title())
                    .strong()
                    .color(dark.text_primary),
            );
            ui.add_space(6.0);
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = Vec2::new(5.0, 5.0);
                for page in BenchPage::ALL {
                    let selected = active_page == page;
                    let btn =
                        theme::animated_pill_button(page.short_label(), selected, dark).small();
                    if ui.add(btn).clicked() && !selected {
                        action.select_bench_page = Some(page);
                    }
                }
            });
            ui.add_space(8.0);
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = Vec2::new(8.0, 6.0);
                let run_label = if params.bench_report_running {
                    "Running All 10…"
                } else {
                    "Run All 10 & Copy Report"
                };
                if ui
                    .add_enabled(
                        !params.bench_report_running,
                        theme::animated_accent_button(run_label, dark).small(),
                    )
                    .clicked()
                {
                    action.run_bench_report = true;
                }
                if ui
                    .add(theme::animated_button("Open Hardware Issue", dark).small())
                    .clicked()
                {
                    action.open_hardware_issue = true;
                }
            });
            if let Some(status) = params.bench_report_status {
                ui.add_space(6.0);
                let (msg, color) = match status {
                    Ok(m) => (m.as_str(), dark.badge_ok_fg),
                    Err(e) => (e.as_str(), dark.badge_warn_fg),
                };
                ui.label(theme::text_caption(msg).color(color));
            }
            if let Some(issue_status) = params.open_issue_status {
                ui.add_space(4.0);
                let (msg, color) = match issue_status {
                    Ok(m) => (m.as_str(), dark.badge_ok_fg),
                    Err(e) => (e.as_str(), dark.badge_warn_fg),
                };
                ui.label(theme::text_caption(msg).color(color));
            }
            if let Some(report) = params.bench_report {
                ui.add_space(4.0);
                ui.label(
                    theme::text_caption(format!(
                        "{} ({} / {}) — {} page(s)",
                        report.adapter_name,
                        report.os,
                        report.arch,
                        report.pages.len()
                    ))
                    .color(dark.text_secondary),
                );
            }
        });
    }

    ui.add_space(10.0);
    overlay_group_card(ui, dark, |ui| {
        let log_label = if params.show_runtime_logs {
            "Hide HLE logs"
        } else {
            "Show HLE logs"
        };
        overlay_setting_row(
            ui,
            dark,
            "Runtime diagnostics",
            "Inspect live HLE and presentation trace lines",
            |ui| {
                if ui
                    .add(theme::animated_button(log_label, dark).small())
                    .clicked()
                {
                    action.toggle_logs = true;
                }
            },
        );
        if params.show_runtime_logs {
            ui.add_space(8.0);
            paint_hairline_divider(ui, ui.available_width(), dark.border_hairline);
            ui.add_space(6.0);
            ScrollArea::vertical()
                .id_salt(("nyxia_overlay_logs", params.session_id))
                .max_height(130.0)
                .show(ui, |ui| {
                    for line in params.logs_snapshot {
                        ui.label(theme::text_mono_caption(line).color(dark.text_secondary));
                    }
                });
        }
    });
}

fn render_audio_page(
    ui: &mut egui::Ui,
    dark: &ThemePalette,
    params: &OverlayParams<'_>,
    action: &mut OverlayAction,
) {
    overlay_group_card(ui, dark, |ui| {
        if overlay_toggle_row(
            ui,
            dark,
            "Mute host audio",
            "Silence all guest audio output for this window",
            params.audio_muted,
        ) {
            action.new_audio_muted = Some(!params.audio_muted);
        }

        overlay_row_divider(ui, dark);

        let mut vol_pct = (params.audio_volume * 100.0).round().clamp(0.0, 100.0);
        overlay_setting_row(
            ui,
            dark,
            "Master volume",
            "Output gain applied to the active audio mix",
            |ui| {
                ui.spacing_mut().item_spacing.x = 8.0;
                ui.add_sized(
                    Vec2::new(36.0, 18.0),
                    egui::Label::new(
                        theme::text_mono_value(format!("{vol_pct:.0}%"))
                            .strong()
                            .color(dark.text_primary),
                    ),
                );
                if accent_slider(ui, dark, 140.0, &mut vol_pct, 0.0..=100.0).changed() {
                    action.new_audio_volume = Some((vol_pct / 100.0).clamp(0.0, 1.0));
                }
            },
        );
    });

    if !params.has_audio {
        ui.add_space(6.0);
        ui.label(
            theme::text_caption(
                "No active audio stream for this session — settings are saved for future sessions.",
            )
            .color(dark.text_muted),
        );
    }
}

fn render_controller_page(ui: &mut egui::Ui, dark: &ThemePalette, params: &OverlayParams<'_>) {
    let connected_count = params.hw_slots.iter().filter(|s| s.connected).count();
    let status_text = match connected_count {
        0 => "No physical controllers detected — keyboard fallback active".to_string(),
        1 => "1 controller connected (hot-plug active)".to_string(),
        n => format!("{n} controllers connected (hot-plug active)"),
    };
    overlay_group_card(ui, dark, |ui| {
        ui.label(
            theme::text_body(status_text)
                .strong()
                .color(dark.text_primary),
        );
        ui.add_space(8.0);
        for (idx, slot) in params.hw_slots.iter().enumerate() {
            if idx > 0 {
                ui.add_space(5.0);
            }
            ui.horizontal(|ui| {
                ui.label(
                    theme::text_body(format!("Controller Slot {}", idx + 1))
                        .color(dark.text_secondary),
                );
                ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                    let status = if slot.connected {
                        "Connected"
                    } else {
                        "Disconnected"
                    };
                    theme::pill_badge(
                        ui,
                        status,
                        if slot.connected {
                            dark.badge_ok_bg
                        } else {
                            dark.bg_card_elevated
                        },
                        if slot.connected {
                            dark.badge_ok_fg
                        } else {
                            dark.text_muted
                        },
                        if slot.connected {
                            dark.accent
                        } else {
                            dark.border_subtle
                        },
                    );
                });
            });
        }
    });

    ui.add_space(10.0);
    ui.label(
        theme::text_badge(format!(
            "KEYBOARD CONTROLS · {}",
            params.input_mapping.preset.label().to_uppercase()
        ))
        .strong()
        .color(dark.text_muted),
    );
    ui.add_space(2.0);
    overlay_group_card(ui, dark, |ui| {
        egui::Grid::new(("nyxia_overlay_kb_controls", params.session_id))
            .num_columns(2)
            .spacing([18.0, 5.0])
            .striped(true)
            .show(ui, |ui| {
                for (control, keys) in params.input_mapping.overlay_binding_rows() {
                    ui.label(theme::text_caption(control).color(dark.text_secondary));
                    ui.label(theme::text_mono_value(keys).color(dark.text_primary));
                    ui.end_row();
                }
            });
    });
}

fn render_performance_page(
    ui: &mut egui::Ui,
    dark: &ThemePalette,
    params: &OverlayParams<'_>,
    action: &mut OverlayAction,
) {
    overlay_group_card(ui, dark, |ui| {
        ui.label(
            theme::text_body("HUD verbosity tier")
                .strong()
                .color(dark.text_primary),
        );
        ui.add_space(2.0);
        ui.label(
            theme::text_caption("Press F3 in-game to cycle tiers anytime").color(dark.text_muted),
        );
        ui.add_space(6.0);
        let tiers: Vec<_> = PerfOverlayLevel::ALL
            .into_iter()
            .map(|tier| (tier, tier.label(), tier.label()))
            .collect();
        if let Some(tier) = overlay_segmented_choice(ui, dark, &tiers, params.perf_level) {
            action.new_perf_level = Some(tier);
        }

        overlay_row_divider(ui, dark);

        let desc = match params.perf_level {
            PerfOverlayLevel::Off => "Performance HUD hidden.",
            PerfOverlayLevel::Minimal => "Compact corner pill with FPS and frame time (ms).",
            PerfOverlayLevel::Detailed => {
                "FPS, 1% lows, frametime sparkline, CPU/Present GPU times, host memory, dedicated VRAM, and RAM."
            }
            PerfOverlayLevel::Developer => {
                "Everything in Detailed plus draw/dispatch counts, live pipelines, shader cache stats, host resources, errors, shader fallbacks, and build hashes."
            }
        };
        ui.label(theme::text_caption(desc).color(dark.text_secondary));
    });
}

/// Render a non-intrusive bottom-right corner toast notification when active.
pub fn render_toast(
    ctx: &egui::Context,
    session_id: u64,
    palette: &ThemePalette,
    toast: &ToastNotification,
    now: Instant,
) {
    if !toast.is_active(now) {
        return;
    }
    let dark = palette.for_dark_overlay();
    let border = if toast.is_error {
        dark.danger
    } else {
        Color32::from_rgba_unmultiplied(255, 255, 255, 28)
    };
    let dot_col = if toast.is_error {
        dark.danger
    } else {
        dark.accent_bright
    };
    let fg = if toast.is_error {
        dark.badge_warn_fg
    } else {
        dark.text_primary
    };
    Area::new(egui::Id::unique(("nyxia_toast", session_id)))
        .order(Order::Tooltip)
        .interactable(false)
        .anchor(Align2::RIGHT_BOTTOM, Vec2::new(-16.0, -16.0))
        .show(ctx, |ui| {
            egui::Frame::NONE
                .fill(Color32::from_rgba_unmultiplied(13, 15, 19, 236))
                .stroke(Stroke::new(1.0, border))
                .corner_radius(CornerRadius::same(8))
                .inner_margin(Margin::symmetric(14, 9))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 7.0;
                        let (dot_rect, _) =
                            ui.allocate_exact_size(Vec2::splat(8.0), Sense::hover());
                        ui.painter().circle_filled(dot_rect.center(), 3.0, dot_col);
                        ui.label(theme::text_body(&toast.message).color(fg));
                    });
                });
        });
}

/// Format the prepared-PSO pill line, e.g. `+12 PSOs prepared · 40 total`.
#[must_use]
pub fn format_compilation_pill_detail(prepared_in_burst: u64, total_prepared: u64) -> String {
    let noun = if prepared_in_burst == 1 {
        "PSO"
    } else {
        "PSOs"
    };
    format!("+{prepared_in_burst} {noun} prepared · {total_prepared} total")
}

/// Format the host-pipeline pill line, e.g. `+3 host pipelines created · 9 total`.
///
/// Always a separate line from [`format_compilation_pill_detail`]: prepared PSOs and host
/// pipelines are different counters and are never summed.
#[must_use]
pub fn format_compilation_pill_host_detail(created_in_burst: u64, total_created: u64) -> String {
    let noun = if created_in_burst == 1 {
        "host pipeline"
    } else {
        "host pipelines"
    };
    format!("+{created_in_burst} {noun} created · {total_created} total")
}

/// Detail lines for the compilation pill, one per counter that advanced in the current burst.
///
/// The prepared-PSO line is included only when `psos_in_burst > 0`, and the host line only when
/// `host_in_burst > 0`, so a host-driven burst after startup never shows `+0 PSOs prepared`, a
/// deferred burst never shows `+0 host pipelines created`, and an in-flight compile with no
/// completions yet shows no detail lines. The two counts are never summed.
#[must_use]
pub fn compilation_pill_detail_lines(
    psos_in_burst: u64,
    psos_total: u64,
    host_in_burst: u64,
    host_total: u64,
) -> Vec<String> {
    let mut lines = Vec::with_capacity(2);
    if psos_in_burst > 0 {
        lines.push(format_compilation_pill_detail(psos_in_burst, psos_total));
    }
    if host_in_burst > 0 {
        lines.push(format_compilation_pill_host_detail(
            host_in_burst,
            host_total,
        ));
    }
    lines
}

/// Render the live bottom-left shader compilation pill.
///
/// Unlike [`render_toast`] it has no fixed expiry: the caller shows it for as long as compilation
/// is in flight or within the tracker's idle grace, using a single calm dark-slate translucent
/// palette and `"Compiling shaders…"` headline throughout its entire display life (including
/// fade-out). The numeric lines reflect completed creations (`prepared`/`created`), kept on
/// separate lines and omitted whenever a counter's burst delta is zero.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn render_compilation_pill(
    ctx: &egui::Context,
    session_id: u64,
    palette: &ThemePalette,
    pill: &CompilationPillState,
) {
    render_compilation_pill_with_stall(ctx, session_id, palette, pill, None);
}

/// Render the live bottom-left shader compilation pill with optional frame-stall feedback
/// matching `native_overlay::rasterize_compilation_pill_layer`.
pub(crate) fn render_compilation_pill_with_stall(
    ctx: &egui::Context,
    session_id: u64,
    palette: &ThemePalette,
    pill: &CompilationPillState,
    frame_stall: Option<Duration>,
) {
    let alpha = pill.fade_alpha.clamp(0.0, 1.0);
    if alpha <= 0.0 {
        return;
    }
    let time_secs = ctx.input(|i| i.time);

    Area::new(egui::Id::unique(("nyxia_compilation_pill", session_id)))
        .order(Order::Tooltip)
        .interactable(false)
        .anchor(Align2::LEFT_BOTTOM, Vec2::new(16.0, -16.0))
        .show(ctx, |ui| {
            render_compilation_pill_card_with_stall(ui, palette, pill, frame_stall, time_secs);
        });
}

/// Render the sharp pixel-art compilation pill card body inside `ui`.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn render_compilation_pill_card(
    ui: &mut egui::Ui,
    palette: &ThemePalette,
    pill: &CompilationPillState,
    time_secs: f64,
) {
    render_compilation_pill_card_with_stall(ui, palette, pill, None, time_secs);
}

/// Render the sharp pixel-art compilation pill card body inside `ui`, matching
/// `native_overlay::rasterize_compilation_pill_layer` (sharp corners, square pulsing indicator,
/// monospace typography, sharp sweeping progress track, and amber stall feedback).
pub(crate) fn render_compilation_pill_card_with_stall(
    ui: &mut egui::Ui,
    palette: &ThemePalette,
    pill: &CompilationPillState,
    frame_stall: Option<Duration>,
    time_secs: f64,
) {
    let alpha = pill.fade_alpha.clamp(0.0, 1.0);
    if alpha <= 0.0 {
        return;
    }

    let dark = palette.for_dark_overlay();
    let stalled_dur = if pill.active {
        frame_stall
            .filter(|&d| d >= crate::native_overlay::COMPILATION_PILL_STALL_FEEDBACK_THRESHOLD)
    } else {
        None
    };
    let is_stalled = stalled_dur.is_some();
    let amber_warn = Color32::from_rgb(245, 158, 11);

    let fill_base = Color32::from_rgba_unmultiplied(13, 15, 19, 230);
    let border_base = Color32::from_rgba_unmultiplied(255, 255, 255, 32);
    let headline_base = dark.text_primary;
    let detail_base = Color32::from_rgb(154, 166, 184);
    let stall_note_base = Color32::from_rgb(218, 192, 148);
    let accent_bright_base = if is_stalled {
        amber_warn
    } else {
        dark.accent_bright
    };
    let bar_fill_base = if is_stalled { amber_warn } else { dark.accent };
    let bar_track_base = Color32::from_rgba_unmultiplied(255, 255, 255, 20);

    let fill = scale_color_alpha(fill_base, alpha);
    let border = scale_color_alpha(border_base, alpha);
    let headline_color = scale_color_alpha(headline_base, alpha);
    let detail_color = scale_color_alpha(detail_base, alpha);
    let stall_note_color = scale_color_alpha(stall_note_base, alpha);
    let bar_fill = scale_color_alpha(bar_fill_base, alpha);
    let bar_track = scale_color_alpha(bar_track_base, alpha);

    let pulse = 0.55 + 0.45 * (0.5 + 0.5 * (time_secs * 5.0).sin()) as f32;
    let dot_color = scale_color_alpha(accent_bright_base, alpha * pulse);
    let halo_color = scale_color_alpha(accent_bright_base, alpha * pulse * 0.25);
    let badge_color = scale_color_alpha(accent_bright_base, alpha);
    let headline = "Compiling shaders…";
    let right_badge = if pill.active {
        format_pill_rate_suffix(pill.psos_per_sec).or_else(|| stalled_dur.map(format_elapsed_mm_ss))
    } else {
        None
    };
    let stall_note = is_stalled.then_some("Large shader in progress…");
    let sweep = Some(indeterminate_sweep_span(time_secs, 0.34));

    let pill_inner_w = COMPILATION_PILL_MIN_WIDTH.max(268.0);
    egui::Frame::NONE
        .fill(fill)
        .stroke(Stroke::new(1.0, border))
        .corner_radius(CornerRadius::ZERO)
        .inner_margin(Margin::symmetric(12, 8))
        .show(ui, |ui| {
            ui.vertical(|ui| {
                ui.set_width(pill_inner_w);
                ui.spacing_mut().item_spacing.y = 3.0;
                ui.horizontal(|ui| {
                    ui.set_width(pill_inner_w);
                    ui.spacing_mut().item_spacing.x = 7.0;
                    let (dot_rect, _) = ui.allocate_exact_size(Vec2::splat(10.0), Sense::hover());
                    let core_rect = Rect::from_center_size(dot_rect.center(), Vec2::splat(6.0));
                    ui.painter()
                        .rect_filled(dot_rect, CornerRadius::ZERO, halo_color);
                    ui.painter()
                        .rect_filled(core_rect, CornerRadius::ZERO, dot_color);
                    ui.label(
                        egui::RichText::new(headline)
                            .font(FontId::monospace(12.0))
                            .strong()
                            .color(headline_color),
                    );
                    if let Some(badge) = right_badge {
                        ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                            ui.label(theme::text_mono_value(badge).strong().color(badge_color));
                        });
                    }
                });
                for line in compilation_pill_detail_lines(
                    pill.psos_prepared_in_burst,
                    pill.psos_prepared_total,
                    pill.created_in_burst,
                    pill.total_created,
                ) {
                    ui.horizontal(|ui| {
                        ui.add_space(17.0);
                        ui.label(theme::text_mono_caption(line).color(detail_color));
                    });
                }
                if let Some(note) = stall_note {
                    ui.horizontal(|ui| {
                        ui.add_space(17.0);
                        ui.label(theme::text_mono_caption(note).color(stall_note_color));
                    });
                }
                ui.add_space(3.0);
                paint_activity_bar_with_radius(
                    ui,
                    pill_inner_w,
                    3.0,
                    CornerRadius::ZERO,
                    bar_track,
                    bar_fill,
                    sweep,
                );
            });
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compilation_pill_detail_counts_prepared_and_host_separately_not_in_flight() {
        assert_eq!(
            format_compilation_pill_detail(1, 9),
            "+1 PSO prepared · 9 total"
        );
        let psos = format_compilation_pill_detail(12, 40);
        assert_eq!(psos, "+12 PSOs prepared · 40 total");
        assert_eq!(
            format_compilation_pill_host_detail(1, 9),
            "+1 host pipeline created · 9 total"
        );
        let host = format_compilation_pill_host_detail(3, 9);
        assert_eq!(host, "+3 host pipelines created · 9 total");
        for text in [&psos, &host] {
            assert!(!text.contains("in-flight") && !text.contains("in flight"));
        }
        // Distinct wording: neither line can be mistaken for the other counter.
        assert!(psos.contains("prepared") && !psos.contains("host") && !psos.contains("created"));
        assert!(host.contains("host") && host.contains("created") && !host.contains("prepared"));
    }

    #[test]
    fn pill_detail_lines_omit_zero_burst_counters_and_never_sum() {
        // Host-driven pill: no `+0 PSOs prepared` line even when `psos_total > 0` from startup.
        assert_eq!(
            compilation_pill_detail_lines(0, 0, 3, 9),
            vec!["+3 host pipelines created \u{b7} 9 total".to_string()]
        );
        assert_eq!(
            compilation_pill_detail_lines(0, 120, 3, 9),
            vec!["+3 host pipelines created \u{b7} 9 total".to_string()]
        );
        // Deferred (PSO-driven) pill: no `+0 host pipelines created` even when `host_total > 0`.
        assert_eq!(
            compilation_pill_detail_lines(12, 40, 0, 0),
            vec!["+12 PSOs prepared \u{b7} 40 total".to_string()]
        );
        assert_eq!(
            compilation_pill_detail_lines(12, 40, 0, 18),
            vec!["+12 PSOs prepared \u{b7} 40 total".to_string()]
        );
        // In-flight compile with nonzero prior session totals but 0 completed in the current burst:
        // emit NO `+0` lines.
        assert!(compilation_pill_detail_lines(0, 50, 0, 12).is_empty());
        // Both active: two separate lines, each with its own number.
        let both = compilation_pill_detail_lines(12, 40, 3, 9);
        assert_eq!(both.len(), 2);
        assert!(both[0].contains("PSOs prepared") && both[1].contains("host pipelines"));
        assert!(both.iter().all(|l| !l.contains("+15") && !l.contains("49")));
        assert!(compilation_pill_detail_lines(0, 0, 0, 0).is_empty());
    }

    #[test]
    fn startup_lines_label_prepared_psos_and_host_pipelines_separately() {
        let psos = format_psos_prepared(1840);
        let host = format_host_pipeline_counts(0, 0);
        assert_eq!(psos, "PSOs prepared: 1840");
        assert_eq!(host, "Host pipelines: 0 graphics · 0 compute");
        assert_eq!(
            format_host_pipeline_counts(12, 4),
            "Host pipelines: 12 graphics · 4 compute"
        );
        for text in [&psos, &host] {
            assert!(!text.contains("in-flight") && !text.contains("in flight"));
        }
    }

    #[test]
    fn format_elapsed_mm_ss_formats_zero_seconds_and_long_runs() {
        assert_eq!(format_elapsed_mm_ss(Duration::from_secs(0)), "00:00");
        assert_eq!(format_elapsed_mm_ss(Duration::from_secs(9)), "00:09");
        assert_eq!(format_elapsed_mm_ss(Duration::from_secs(65)), "01:05");
        assert_eq!(format_elapsed_mm_ss(Duration::from_secs(6005)), "100:05");
    }

    #[test]
    fn format_pipeline_counts_matches_expected_contract() {
        assert_eq!(format_pipeline_counts(12, 4), "12 graphics · 4 compute");
        assert_eq!(format_pipeline_counts(0, 0), "0 graphics · 0 compute");
    }

    #[test]
    fn startup_screen_headline_maps_cache_load_statuses() {
        let load = |status, loaded_compiled| ShaderDiskCacheLoadOutcome {
            status,
            loaded_compiled,
            loaded_exceeded_budget: 0,
            loaded_failed: 0,
            loaded_by_bucket: [0; nyxia_d3d12::TRANSLATOR_BUCKET_COUNT],
            dropped_by_bucket: [0; nyxia_d3d12::TRANSLATOR_BUCKET_COUNT],
            file_bytes: 0,
        };

        assert_eq!(startup_screen_headline(None), ("Preparing shaders…", None));
        assert_eq!(
            startup_screen_headline(Some(load(ShaderDiskCacheLoadStatus::Loaded, 0))),
            ("Preparing shaders…", None)
        );
        assert_eq!(
            startup_screen_headline(Some(load(ShaderDiskCacheLoadStatus::Loaded, 128))),
            (
                "Preparing shaders…",
                Some("Loaded 128 cached shaders".to_string())
            )
        );
        let (fp_head, fp_sub) = startup_screen_headline(Some(load(
            ShaderDiskCacheLoadStatus::FingerprintMismatch,
            0,
        )));
        assert_eq!(fp_head, "Rebuilding shader cache…");
        assert_eq!(
            fp_sub.as_deref(),
            Some("Translator updated — refreshing cached shaders")
        );

        let (miss_head, miss_sub) =
            startup_screen_headline(Some(load(ShaderDiskCacheLoadStatus::Missing, 0)));
        assert_eq!(miss_head, "Building shader cache…");
        assert_eq!(
            miss_sub.as_deref(),
            Some("First launch — future startups will be faster")
        );

        for status in [
            ShaderDiskCacheLoadStatus::Corrupt,
            ShaderDiskCacheLoadStatus::VersionMismatch,
            ShaderDiskCacheLoadStatus::ChecksumMismatch,
            ShaderDiskCacheLoadStatus::Oversize,
            ShaderDiskCacheLoadStatus::ReadFailed,
        ] {
            let (head, sub) = startup_screen_headline(Some(load(status, 0)));
            assert_eq!(head, "Rebuilding shader cache…", "{status:?}");
            assert_eq!(
                sub.as_deref(),
                Some("Refreshing invalid shader cache"),
                "{status:?}"
            );
        }
    }

    #[test]
    fn format_checkpoint_line_and_bytes_handle_empty_and_saved_outcomes() {
        assert_eq!(format_cache_bytes(512), "512 B");
        assert_eq!(format_cache_bytes(2048), "2.0 KiB");
        assert_eq!(format_cache_bytes(3 * 1024 * 1024), "3.0 MiB");

        assert_eq!(format_checkpoint_line(None), None);
        assert_eq!(
            format_checkpoint_line(Some(ShaderDiskCacheSaveOutcome {
                saved: false,
                saved_entries: 0,
                saved_bytes: 0,
                truncated_at_cap: false,
            })),
            None
        );
        assert_eq!(
            format_checkpoint_line(Some(ShaderDiskCacheSaveOutcome {
                saved: true,
                saved_entries: 420,
                saved_bytes: 2 * 1024 * 1024,
                truncated_at_cap: false,
            })),
            Some("Checkpoint saved: 420 entries (2.0 MiB)".to_string())
        );
    }

    #[test]
    fn format_shader_cache_line_computes_true_lookup_hit_ratio() {
        assert_eq!(format_shader_cache_line(0, 0), "Shader lookups: 0 hits");
        assert!(!format_shader_cache_line(0, 0).contains('%'));
        assert_eq!(
            format_shader_cache_line(500, 0),
            "Shader lookups: 100% cached · 500 hits"
        );
        assert_eq!(
            format_shader_cache_line(0, 80),
            "Shader lookups: 0% cached · 0 hits · 80 new"
        );
        assert_eq!(
            format_shader_cache_line(1240, 82),
            "Shader lookups: 94% cached · 1240 hits · 82 new"
        );
        assert!(
            format_shader_cache_line(u64::MAX, u64::MAX).starts_with("Shader lookups: 50% cached")
        );
    }

    #[test]
    fn format_rate_idle_and_sweep_helpers_guard_boundaries() {
        for bad in [
            None,
            Some(0.0),
            Some(-5.0),
            Some(f64::NAN),
            Some(f64::INFINITY),
        ] {
            assert_eq!(format_psos_per_sec(bad), None);
            assert_eq!(format_pill_rate_suffix(bad), None);
        }
        assert_eq!(
            format_psos_per_sec(Some(42.5)).as_deref(),
            Some("42.5 PSOs/s")
        );
        assert_eq!(
            format_pill_rate_suffix(Some(18.4)).as_deref(),
            Some("· 18.4/s")
        );

        assert_eq!(format_startup_idle_line(None), None);
        assert_eq!(
            format_startup_idle_line(Some(Duration::from_millis(2999))),
            None
        );
        assert_eq!(
            format_startup_idle_line(Some(Duration::from_secs(3))).as_deref(),
            Some("Compiling large shader… (idle 3s)")
        );
        assert_eq!(
            format_startup_idle_line(Some(Duration::from_secs(12))).as_deref(),
            Some("Compiling large shader… (idle 12s)")
        );

        for t in [0.0, 0.5, 1.3, 10.0, f64::NAN, f64::INFINITY] {
            let (s, e) = indeterminate_sweep_span(t, 0.30);
            assert!((0.0..=1.0).contains(&s) && (0.0..=1.0).contains(&e) && e > s);
        }

        let base = Color32::from_rgba_unmultiplied(16, 185, 129, 200);
        assert_eq!(scale_color_alpha(base, 1.0), base);
        assert_eq!(scale_color_alpha(base, 0.0), Color32::TRANSPARENT);
        assert!(scale_color_alpha(base, 0.5).a() < base.a());
    }

    #[test]
    fn render_startup_pipeline_screen_renders_without_panic() {
        let ctx = egui::Context::default();
        let palette = crate::theme::ThemeId::EmeraldDark.palette();
        let progress = StartupPipelineProgress {
            elapsed: Duration::from_secs(75),
            psos_prepared: 1540,
            host_gfx_pipelines: 1200,
            host_compute_pipelines: 340,
            cache_hits: 500,
            cache_misses: 800,
            cache_load: Some(ShaderDiskCacheLoadOutcome {
                status: ShaderDiskCacheLoadStatus::FingerprintMismatch,
                loaded_compiled: 0,
                loaded_exceeded_budget: 0,
                loaded_failed: 0,
                loaded_by_bucket: [0; nyxia_d3d12::TRANSLATOR_BUCKET_COUNT],
                dropped_by_bucket: [0; nyxia_d3d12::TRANSLATOR_BUCKET_COUNT],
                file_bytes: 4096,
            }),
            checkpoint: Some(ShaderDiskCacheSaveOutcome {
                saved: true,
                saved_entries: 300,
                saved_bytes: 512 * 1024,
                truncated_at_cap: false,
            }),
            psos_per_sec: Some(42.5),
            idle_for: Some(Duration::from_secs(4)),
        };
        let raw_input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(1280.0, 720.0),
            )),
            ..Default::default()
        };
        let mut output = ctx.run_pass(raw_input.clone(), |c| {
            c.root_ui(|ui| {
                egui::CentralPanel::default().show(ui, |ui| {
                    render_startup_pipeline_screen(ui, &palette, &progress);
                });
            });
        });
        output.textures_delta.clear();
        assert!(!output.shapes.is_empty());
        let repaint_delay = output
            .viewport_output
            .values()
            .map(|v| v.repaint_delay)
            .min()
            .expect("viewport repaint delay");
        assert!(repaint_delay <= Duration::from_millis(100));
        let mut texts = Vec::new();
        for clipped in &output.shapes {
            collect_shape_texts(&clipped.shape, &mut texts);
        }
        let joined = texts.join("\n");
        for needle in [
            "Rebuilding shader cache…",
            "Translator updated — refreshing cached shaders",
            "PSOs prepared: 1540 · 42.5 PSOs/s",
            "Host pipelines: 1200 graphics · 340 compute",
            "Shader lookups: 38% cached · 500 hits · 800 new",
            "Checkpoint saved: 300 entries (512.0 KiB)",
            "Elapsed: 01:15",
            "Compiling large shader… (idle 4s)",
        ] {
            assert!(
                joined.contains(needle),
                "missing `{needle}` in startup screen text:\n{joined}"
            );
        }
        assert!(!joined.contains("fingerprint_mismatch"));
        assert!(!joined.contains("in flight") && !joined.contains("in-flight"));

        // Idle sub-line must stay hidden below the 3s threshold.
        let active_progress = StartupPipelineProgress {
            idle_for: Some(Duration::from_secs(2)),
            ..progress
        };
        let mut active_out = ctx.run_pass(raw_input, |c| {
            c.root_ui(|ui| {
                egui::CentralPanel::default().show(ui, |ui| {
                    render_startup_pipeline_screen(ui, &palette, &active_progress);
                });
            });
        });
        active_out.textures_delta.clear();
        let active_joined = active_out
            .shapes
            .iter()
            .filter_map(|s| match &s.shape {
                egui::Shape::Text(t) => Some(t.galley.job.text.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("\n");
        assert!(!active_joined.contains("Compiling large shader"));
    }

    fn collect_shape_texts(shape: &egui::Shape, out: &mut Vec<String>) {
        match shape {
            egui::Shape::Text(t) => out.push(t.galley.job.text.clone()),
            egui::Shape::Vec(children) => {
                for child in children {
                    collect_shape_texts(child, out);
                }
            }
            _ => {}
        }
    }

    fn collect_rect_shapes(shape: &egui::Shape, out: &mut Vec<(egui::Rect, Color32)>) {
        match shape {
            egui::Shape::Rect(r) => out.push((r.rect, r.fill)),
            egui::Shape::Vec(children) => {
                for child in children {
                    collect_rect_shapes(child, out);
                }
            }
            _ => {}
        }
    }

    #[test]
    fn render_compilation_pill_renders_active_settling_and_faded_states() {
        let ctx = egui::Context::default();
        let raw_input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(1280.0, 720.0),
            )),
            ..Default::default()
        };

        // Active pill with rate and both counters kept separate.
        let active_pill = CompilationPillState {
            created_in_burst: 3,
            total_created: 9,
            psos_prepared_in_burst: 12,
            psos_prepared_total: 40,
            active: true,
            psos_per_sec: Some(18.4),
            fade_alpha: 1.0,
        };
        let dark = crate::theme::ThemeId::EmeraldDark.palette();
        // Run two passes so anchored Area layout stabilizes.
        let mut warmup = ctx.run_pass(raw_input.clone(), |c| {
            render_compilation_pill(c, 1, &dark, &active_pill);
        });
        warmup.textures_delta.clear();
        let mut active_out = ctx.run_pass(raw_input.clone(), |c| {
            render_compilation_pill(c, 1, &dark, &active_pill);
        });
        active_out.textures_delta.clear();
        assert!(!active_out.shapes.is_empty());
        let mut texts = Vec::new();
        for clipped in &active_out.shapes {
            collect_shape_texts(&clipped.shape, &mut texts);
        }
        let active_texts = texts.join("\n");
        for needle in [
            "Compiling shaders…",
            "· 18.4/s",
            "+12 PSOs prepared · 40 total",
            "+3 host pipelines created · 9 total",
        ] {
            assert!(
                active_texts.contains(needle),
                "missing `{needle}` in active pill:\n{active_texts}"
            );
        }
        assert!(!active_texts.contains("in flight") && !active_texts.contains("+15"));
        // Verify pill width stays compact (never balloons to full viewport width).
        let max_shape_w = active_out
            .shapes
            .iter()
            .map(|s| s.shape.visual_bounding_rect().width())
            .fold(0.0_f32, f32::max);
        assert!(
            max_shape_w >= COMPILATION_PILL_MIN_WIDTH && max_shape_w < 600.0,
            "unexpected pill width: {max_shape_w}"
        );

        // #1080: egui fallback pill must use sharp pixel-art styling (zero corner radius on
        // card, square indicator dot, and progress bar; zero circular shapes).
        fn assert_sharp_pixel_art_shapes(shape: &egui::Shape, rect_count: &mut usize) {
            match shape {
                egui::Shape::Rect(r) => {
                    *rect_count += 1;
                    assert_eq!(
                        r.corner_radius,
                        CornerRadius::ZERO,
                        "compilation pill rect must have sharp corners: {:?}",
                        r.corner_radius
                    );
                }
                egui::Shape::Circle(c) => {
                    panic!("compilation pill must use square pixel indicator, found circle: {c:?}");
                }
                egui::Shape::Vec(children) => {
                    for child in children {
                        assert_sharp_pixel_art_shapes(child, rect_count);
                    }
                }
                _ => {}
            }
        }
        let mut rect_count = 0usize;
        for clipped in &active_out.shapes {
            assert_sharp_pixel_art_shapes(&clipped.shape, &mut rect_count);
        }
        assert!(
            rect_count >= 4,
            "expected card, square dot halo/core, and progress track/fill rects (found {rect_count})"
        );

        // Stall feedback on the egui fallback path matches the native overlay treatment.
        let stalled_pill = CompilationPillState {
            psos_per_sec: None,
            ..active_pill
        };
        let mut stall_warm = ctx.run_pass(raw_input.clone(), |c| {
            render_compilation_pill_with_stall(
                c,
                99,
                &dark,
                &stalled_pill,
                Some(Duration::from_secs(14)),
            );
        });
        stall_warm.textures_delta.clear();
        let mut stall_out = ctx.run_pass(raw_input.clone(), |c| {
            render_compilation_pill_with_stall(
                c,
                99,
                &dark,
                &stalled_pill,
                Some(Duration::from_secs(14)),
            );
        });
        stall_out.textures_delta.clear();
        let mut stall_texts = Vec::new();
        let mut stall_rects = 0usize;
        for clipped in &stall_out.shapes {
            collect_shape_texts(&clipped.shape, &mut stall_texts);
            assert_sharp_pixel_art_shapes(&clipped.shape, &mut stall_rects);
        }
        let stall_joined = stall_texts.join("\n");
        assert!(
            stall_joined.contains("Large shader in progress…") && stall_joined.contains("00:14"),
            "missing stall reassurance/elapsed badge:\n{stall_joined}"
        );

        // Fading pill mid-fade (both dark and light themes): keeps the same calm dark-slate
        // "Compiling shaders…" treatment and NEVER flashes green "Shaders ready", while omitting
        // the stale throughput suffix.
        let fading_pill = CompilationPillState {
            active: false,
            fade_alpha: 0.5,
            ..active_pill
        };
        for (idx, theme_id) in [
            crate::theme::ThemeId::EmeraldDark,
            crate::theme::ThemeId::EmeraldLight,
            crate::theme::ThemeId::BlueDark,
        ]
        .into_iter()
        .enumerate()
        {
            let pal = theme_id.palette();
            let sid = 10 + idx as u64;
            let mut warm = ctx.run_pass(raw_input.clone(), |c| {
                render_compilation_pill(c, sid, &pal, &fading_pill);
            });
            warm.textures_delta.clear();
            let mut fading_out = ctx.run_pass(raw_input.clone(), |c| {
                render_compilation_pill(c, sid, &pal, &fading_pill);
            });
            fading_out.textures_delta.clear();
            let mut s_texts = Vec::new();
            for clipped in &fading_out.shapes {
                collect_shape_texts(&clipped.shape, &mut s_texts);
            }
            let joined = s_texts.join("\n");
            assert!(
                joined.contains("Compiling shaders…"),
                "missing calm `Compiling shaders…` during fade for {theme_id:?}:\n{joined}"
            );
            assert!(
                !joined.contains("Shaders ready"),
                "must never flash `Shaders ready` for {theme_id:?}:\n{joined}"
            );
            assert!(!joined.contains("· 18.4/s"));
            assert!(!joined.contains('✓'));
            // Verify fading pill keeps the calm dark-slate fill (never green badge_ok_bg) and
            // retains the narrower indeterminate sweep rather than filling the full track solidly.
            let mut rects = Vec::new();
            for clipped in &fading_out.shapes {
                collect_rect_shapes(&clipped.shape, &mut rects);
            }
            let pill_bg = rects
                .iter()
                .filter(|(r, c)| r.height() > 10.0 && c.a() > 0)
                .max_by(|(a, _), (b, _)| a.width().total_cmp(&b.width()))
                .map(|(_, c)| *c)
                .expect("fading pill background rect");
            assert!(
                pill_bg.r() <= pill_bg.g() && pill_bg.g() <= pill_bg.b(),
                "fading pill background must stay dark-slate (not green badge_ok_bg) for {theme_id:?}: {pill_bg:?}"
            );
            assert!(
                pill_bg.a() < 208,
                "fading pill background alpha must be reduced at fade_alpha=0.5 for {theme_id:?}: {pill_bg:?}"
            );
            let bar_rects: Vec<egui::Rect> = rects
                .iter()
                .filter(|(r, _)| (r.height() - 3.0).abs() < 0.25)
                .map(|(r, _)| *r)
                .collect();
            assert_eq!(
                bar_rects.len(),
                2,
                "expected track + sweep bar rects for {theme_id:?}"
            );
            assert!(
                bar_rects[1].width() < bar_rects[0].width() * 0.5,
                "fading bar must stay an indeterminate sweep, not a solid full bar ({:?})",
                bar_rects
            );
        }

        // Zero fade_alpha emits no shapes.
        let hidden_pill = CompilationPillState {
            active: false,
            fade_alpha: 0.0,
            ..active_pill
        };
        let mut hidden_out = ctx.run_pass(raw_input, |c| {
            render_compilation_pill(c, 3, &dark, &hidden_pill);
        });
        hidden_out.textures_delta.clear();
        assert!(hidden_out.shapes.is_empty());
    }

    #[test]
    fn overlay_state_toggle_resets_to_menu_on_open() {
        let mut st = OverlayState::default();
        assert!(!st.open);
        st.toggle();
        assert!(st.open);
        assert_eq!(st.page, OverlayPage::Menu);
        st.page = OverlayPage::Audio;
        st.toggle();
        assert!(!st.open);
        st.toggle();
        assert!(st.open);
        assert_eq!(st.page, OverlayPage::Menu);
        st.close();
        assert!(!st.open);
    }

    #[test]
    fn toast_expires_after_duration() {
        let start = Instant::now();
        let toast = ToastNotification::new("Saved", false, start);
        assert!(toast.is_active(start));
        assert!(toast.is_active(start + Duration::from_millis(2499)));
        assert!(!toast.is_active(start + ToastNotification::DURATION));
    }

    #[test]
    fn controller_binding_table_covers_all_controls() {
        let joined = InputMapping::default()
            .overlay_binding_rows()
            .into_iter()
            .map(|(c, k)| format!("{c}: {k}"))
            .collect::<Vec<_>>()
            .join("\n");
        for needle in [
            "A / B / X / Y",
            "Space or Enter / Backspace / X / Y",
            "Menu / View",
            "Esc / Tab",
            "D-Pad",
            "Arrow keys",
            "Left Stick",
            "W / A / S / D",
            "Right Stick",
            "I / J / K / L",
            "LB / RB",
            "Q / E",
            "LT / RT",
            "Z / C",
            "LS / RS Click",
            "F / H",
        ] {
            assert!(
                joined.contains(needle),
                "missing binding entry `{needle}` in controller table"
            );
        }
    }

    fn collect_text_colors(shape: &egui::Shape, out: &mut Vec<(String, Color32)>) {
        match shape {
            egui::Shape::Text(t) => {
                let col = t
                    .galley
                    .job
                    .sections
                    .first()
                    .map(|s| s.format.color)
                    .unwrap_or(t.override_text_color.unwrap_or(Color32::TRANSPARENT));
                out.push((t.galley.job.text.clone(), col));
            }
            egui::Shape::Vec(children) => {
                for child in children {
                    collect_text_colors(child, out);
                }
            }
            _ => {}
        }
    }

    fn sample_overlay_params<'a>(
        hw_slots: &'a [GamepadState; MAX_GAMEPAD_SLOTS],
        input_mapping: &'a InputMapping,
        logs: &'a [String],
    ) -> OverlayParams<'a> {
        OverlayParams {
            session_id: 42,
            title_name: "Homebrew Sample",
            adapter_name: "Reference Vulkan 1.3 GPU",
            fullscreen: true,
            always_on_top: false,
            preserve_aspect_ratio: true,
            native_vulkan_present_enabled: true,
            show_compilation_indicator: true,
            native_present_status: NativePresentStatus::ActiveGpuOverlay,
            mouse_capture_enabled: false,
            mouse_captured: false,
            mouse_release_shortcut: MouseReleaseShortcut::default(),
            frame_cap_mode: FrameCapMode::Fps60,
            upscaler_backend: UpscalerBackend::BuiltInTemporal,
            upscaler_quality: UpscalerQuality::Quality,
            upscaler_sharpness: 0.45,
            perf_level: PerfOverlayLevel::Detailed,
            audio_volume: 0.80,
            audio_muted: false,
            has_audio: true,
            can_pause: false,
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

    #[test]
    fn light_theme_overlay_keeps_high_contrast_dark_surfaces_across_all_pages() {
        let light_palette = crate::theme::ThemeId::EmeraldLight.palette();
        let mut hw_slots = [GamepadState::default(); MAX_GAMEPAD_SLOTS];
        hw_slots[0].connected = true;
        hw_slots[1].connected = true;
        let input_mapping = InputMapping::default();
        let logs = vec!["[HLE] sample trace line".to_string()];
        let params = sample_overlay_params(&hw_slots, &input_mapping, &logs);

        let raw_input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(1280.0, 720.0),
            )),
            time: Some(0.0),
            ..Default::default()
        };

        let pages = [
            (OverlayPage::Menu, "Frame Cap"),
            (OverlayPage::Display, "Presentation status:"),
            (OverlayPage::Graphics, "Upscaling backend"),
            (OverlayPage::Audio, "Master volume"),
            (OverlayPage::Controller, "2 controllers connected"),
            (OverlayPage::Performance, "HUD verbosity tier"),
        ];

        for (page, expected_needle) in pages {
            let ctx = egui::Context::default();
            theme::apply_nyxia_theme(&ctx, &light_palette, true);
            let mut state = OverlayState { open: true, page };

            let mut out = ctx.run_pass(raw_input.clone(), |c| {
                let _ = render_in_game_overlay(c, &light_palette, &mut state, &params);
            });
            out.textures_delta.clear();
            let mut out = ctx.run_pass(raw_input.clone(), |c| {
                let _ = render_in_game_overlay(c, &light_palette, &mut state, &params);
            });
            out.textures_delta.clear();

            let mut text_entries = Vec::new();
            let mut rects = Vec::new();
            for clipped in &out.shapes {
                collect_text_colors(&clipped.shape, &mut text_entries);
                collect_rect_shapes(&clipped.shape, &mut rects);
            }
            let joined = text_entries
                .iter()
                .map(|(t, _)| t.as_str())
                .collect::<Vec<_>>()
                .join("\n");
            assert!(
                joined.contains(expected_needle),
                "page {page:?} missing `{expected_needle}`:\n{joined}"
            );

            // Overlay panel card rect must remain dark (never white light-theme card).
            let card_bg = rects
                .iter()
                .filter(|(r, c)| r.width() >= 480.0 && r.width() <= 680.0 && c.a() >= 200)
                .map(|(_, c)| *c)
                .next()
                .expect("dark overlay card rect");
            let card_luma = (0.2126 * f32::from(card_bg.r())
                + 0.7152 * f32::from(card_bg.g())
                + 0.0722 * f32::from(card_bg.b()))
                / 255.0;
            assert!(
                card_luma < 0.22,
                "overlay card on {page:?} leaked Light background: {card_bg:?} (luma={card_luma:.2})"
            );

            // Primary title text must remain high-luma white/near-white on the dark panel.
            let title_col = text_entries
                .iter()
                .find(|(t, _)| t == "Homebrew Sample")
                .map(|(_, c)| *c)
                .expect("title label color");
            let title_luma = (0.2126 * f32::from(title_col.r())
                + 0.7152 * f32::from(title_col.g())
                + 0.0722 * f32::from(title_col.b()))
                / 255.0;
            assert!(
                title_luma > 0.80,
                "overlay title on {page:?} has low luma on dark card: {title_col:?} (luma={title_luma:.2})"
            );
        }
    }

    #[test]
    #[ignore]
    fn dump_slice2_preview_pngs() {
        use std::path::PathBuf;

        use gantry_host_api::device::MemoryBudgetUsage;
        use nyxia_d3d12::trace::GpuExecutionMilestonesSnapshot;
        use nyxia_d3d12::{FssmEmitCounters, SessionHostResourceStats, ShaderCacheStats};

        use crate::headless_png::{encode_rgba_png, render_egui_closure_rgba};
        use crate::perf_hud::{
            FrameTimeHistory, PerfHudSnapshot, SystemMemorySnapshot, render_perf_hud,
            render_perf_hud_card,
        };

        let out_dir = std::env::var_os("NYXIA_SLICE2_PREVIEW_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| std::env::temp_dir().join("nyxia-slice2-preview"));
        std::fs::create_dir_all(&out_dir).expect("create preview dir");

        let mut hw_slots = [GamepadState::default(); MAX_GAMEPAD_SLOTS];
        hw_slots[0].connected = true;
        let input_mapping = InputMapping::default();
        let logs = vec![
            "[HLE] CreateCommandQueue (DIRECT) -> ok".to_string(),
            "[HLE] CreateSwapChainForCoreWindow (1280x720) -> ok".to_string(),
        ];

        let mut hist = FrameTimeHistory::new(96);
        for i in 0..96 {
            let wave = ((i as f32) * 0.25).sin() * 0.85;
            let bump = if i == 54 { 4.2 } else { 0.0 };
            hist.push_frame_ms(16.67 + wave + bump);
        }

        let snap = PerfHudSnapshot {
            fps: 60.0,
            frame_time_ms: 16.67,
            one_percent_low_fps: 56.4,
            cpu_frame_ms: Some(16.60),
            gpu_frame_ms: Some(0.42),
            gpu_util_pct: None,
            dedicated_vram: Some(MemoryBudgetUsage {
                device_local_usage: 2 * 1024 * 1024 * 1024,
                device_local_budget: 8 * 1024 * 1024 * 1024,
            }),
            device_memory_budget: None,
            system_mem: SystemMemorySnapshot {
                process_ram_bytes: Some(512 * 1024 * 1024),
                system_ram_used_bytes: Some(12 * 1024 * 1024 * 1024),
                system_ram_total_bytes: Some(32 * 1024 * 1024 * 1024),
            },
            milestones: GpuExecutionMilestonesSnapshot {
                draw_calls: 412,
                compute_dispatches: 64,
                ..GpuExecutionMilestonesSnapshot::default()
            },
            resources: Some(SessionHostResourceStats {
                live_buffer_bytes: 256 * 1024 * 1024,
                live_texture_estimated_bytes: 192 * 1024 * 1024,
                live_heap_bytes: 64 * 1024 * 1024,
                ..SessionHostResourceStats::default()
            }),
            shader_cache: Some(ShaderCacheStats {
                hits: 1420,
                misses: 38,
                ..ShaderCacheStats::default()
            }),
            fssm_fallbacks: FssmEmitCounters::default(),
            validation_errors: 0,
            guest_faults: Some(0),
            present_mode_label: "Native Vulkan (GPU overlay)",
            nyxia_sha: "22696e3",
            gantry_sha: "8a1f4c2",
        };

        let active_pill = CompilationPillState {
            created_in_burst: 0,
            total_created: 0,
            psos_prepared_in_burst: 12,
            psos_prepared_total: 40,
            active: true,
            psos_per_sec: Some(18.4),
            fade_alpha: 1.0,
        };
        let fading_pill = CompilationPillState {
            active: false,
            fade_alpha: 0.55,
            ..active_pill
        };

        let paint_game_backdrop = |ctx: &egui::Context| {
            Area::new(egui::Id::unique("preview_game_backdrop"))
                .order(Order::Background)
                .fixed_pos(Pos2::ZERO)
                .show(ctx, |ui| {
                    let rect = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 720.0));
                    let _ = ui.allocate_exact_size(rect.size(), Sense::hover());
                    let p = ui.painter();
                    p.rect_filled(rect, CornerRadius::ZERO, Color32::from_rgb(7, 11, 16));
                    // Subtle atmospheric emerald studio glow behind center scene.
                    for (r, alpha) in [(420.0, 10), (280.0, 16), (160.0, 22)] {
                        p.circle_filled(
                            Pos2::new(820.0, 290.0),
                            r,
                            Color32::from_rgba_unmultiplied(16, 185, 129, alpha),
                        );
                    }
                    // Horizon silhouettes for realistic game-viewport contrast.
                    p.add(egui::Shape::convex_polygon(
                        vec![
                            Pos2::new(0.0, 520.0),
                            Pos2::new(180.0, 390.0),
                            Pos2::new(340.0, 560.0),
                            Pos2::new(0.0, 720.0),
                        ],
                        Color32::from_rgb(5, 8, 12),
                        Stroke::NONE,
                    ));
                    p.add(egui::Shape::convex_polygon(
                        vec![
                            Pos2::new(980.0, 560.0),
                            Pos2::new(1160.0, 340.0),
                            Pos2::new(1280.0, 410.0),
                            Pos2::new(1280.0, 720.0),
                        ],
                        Color32::from_rgb(5, 8, 12),
                        Stroke::NONE,
                    ));
                });
        };

        let write_png = |name: &str, rgba: &[u8]| {
            let png = encode_rgba_png(1280, 720, rgba).expect("encode png");
            let path = out_dir.join(name);
            std::fs::write(&path, png).expect("write png");
            println!("wrote {}", path.display());
        };

        // 1. Overview (Dark launcher theme) + Detailed F3 HUD + Compilation Pill
        {
            let palette = crate::theme::ThemeId::EmeraldDark.palette();
            let params = sample_overlay_params(&hw_slots, &input_mapping, &logs);
            let mut state = OverlayState {
                open: true,
                page: OverlayPage::Menu,
            };
            let rgba = render_egui_closure_rgba(1280, 720, [7, 11, 16, 255], 0.65, |ctx| {
                theme::apply_nyxia_theme(ctx, &palette, true);
                paint_game_backdrop(ctx);
                render_perf_hud(ctx, 1, PerfOverlayLevel::Detailed, &palette, &hist, &snap);
                render_compilation_pill(ctx, 1, &palette, &active_pill);
                let _ = render_in_game_overlay(ctx, &palette, &mut state, &params);
            });
            write_png("after_overlay_overview_dark.png", &rgba);
        }

        // 2. Overview invoked with EmeraldLight launcher theme (proving for_dark_overlay safety!)
        {
            let light_palette = crate::theme::ThemeId::EmeraldLight.palette();
            let params = sample_overlay_params(&hw_slots, &input_mapping, &logs);
            let mut state = OverlayState {
                open: true,
                page: OverlayPage::Menu,
            };
            let rgba = render_egui_closure_rgba(1280, 720, [7, 11, 16, 255], 0.65, |ctx| {
                theme::apply_nyxia_theme(ctx, &light_palette, true);
                paint_game_backdrop(ctx);
                render_perf_hud(
                    ctx,
                    2,
                    PerfOverlayLevel::Detailed,
                    &light_palette,
                    &hist,
                    &snap,
                );
                render_compilation_pill(ctx, 2, &light_palette, &active_pill);
                let _ = render_in_game_overlay(ctx, &light_palette, &mut state, &params);
            });
            write_png("after_overlay_overview_light_launcher.png", &rgba);
        }

        // 3. Graphics page (with Capability Bench & logs visible)
        {
            let palette = crate::theme::ThemeId::EmeraldDark.palette();
            let mut params = sample_overlay_params(&hw_slots, &input_mapping, &logs);
            params.bench_active_page = Some(BenchPage::ALL[0]);
            let mut state = OverlayState {
                open: true,
                page: OverlayPage::Graphics,
            };
            let rgba = render_egui_closure_rgba(1280, 720, [7, 11, 16, 255], 0.65, |ctx| {
                theme::apply_nyxia_theme(ctx, &palette, true);
                paint_game_backdrop(ctx);
                render_perf_hud(ctx, 3, PerfOverlayLevel::Minimal, &palette, &hist, &snap);
                let _ = render_in_game_overlay(ctx, &palette, &mut state, &params);
            });
            write_png("after_overlay_graphics.png", &rgba);
        }

        // 4. All 3 F3 HUD tiers side by side
        {
            let palette = crate::theme::ThemeId::EmeraldDark.palette();
            let rgba = render_egui_closure_rgba(1280, 720, [11, 13, 17, 255], 0.0, |ctx| {
                theme::apply_nyxia_theme(ctx, &palette, true);
                ctx.root_ui(|ui| {
                    egui::CentralPanel::default()
                        .frame(
                            egui::Frame::NONE
                                .fill(Color32::from_rgb(11, 13, 17))
                                .inner_margin(Margin::symmetric(36, 22)),
                        )
                        .show(ui, |ui| {
                            ui.label(
                                theme::text_section_title("F3 Performance HUD — All Tiers")
                                    .color(palette.text_primary),
                            );
                            ui.add_space(4.0);
                            ui.label(
                                theme::text_caption(
                                    "Minimal compact pill · Detailed tabular telemetry · Developer full diagnostics",
                                )
                                .color(palette.text_muted),
                            );
                            ui.add_space(16.0);
                            ui.horizontal_top(|ui| {
                                ui.spacing_mut().item_spacing.x = 32.0;
                                ui.vertical(|ui| {
                                    ui.label(
                                        theme::text_badge("MINIMAL")
                                            .strong()
                                            .color(palette.text_muted),
                                    );
                                    ui.add_space(8.0);
                                    render_perf_hud_card(
                                        ui,
                                        PerfOverlayLevel::Minimal,
                                        &palette,
                                        &hist,
                                        &snap,
                                    );
                                });
                                ui.vertical(|ui| {
                                    ui.label(
                                        theme::text_badge("DETAILED")
                                            .strong()
                                            .color(palette.text_muted),
                                    );
                                    ui.add_space(8.0);
                                    render_perf_hud_card(
                                        ui,
                                        PerfOverlayLevel::Detailed,
                                        &palette,
                                        &hist,
                                        &snap,
                                    );
                                });
                                ui.vertical(|ui| {
                                    ui.label(
                                        theme::text_badge("DEVELOPER")
                                            .strong()
                                            .color(palette.text_muted),
                                    );
                                    ui.add_space(8.0);
                                    render_perf_hud_card(
                                        ui,
                                        PerfOverlayLevel::Developer,
                                        &palette,
                                        &hist,
                                        &snap,
                                    );
                                });
                            });
                        });
                });
            });
            write_png("after_perf_hud_tiers.png", &rgba);
        }

        // 5. Branded Startup Splash + Active & Fading Compilation Pills
        {
            let palette = crate::theme::ThemeId::EmeraldDark.palette();
            let progress = StartupPipelineProgress {
                elapsed: Duration::from_secs(75),
                psos_prepared: 1540,
                host_gfx_pipelines: 0,
                host_compute_pipelines: 0,
                cache_hits: 1420,
                cache_misses: 88,
                cache_load: Some(ShaderDiskCacheLoadOutcome {
                    status: ShaderDiskCacheLoadStatus::FingerprintMismatch,
                    loaded_compiled: 0,
                    loaded_exceeded_budget: 0,
                    loaded_failed: 0,
                    loaded_by_bucket: [0; nyxia_d3d12::TRANSLATOR_BUCKET_COUNT],
                    dropped_by_bucket: [0; nyxia_d3d12::TRANSLATOR_BUCKET_COUNT],
                    file_bytes: 4096,
                }),
                checkpoint: Some(ShaderDiskCacheSaveOutcome {
                    saved: true,
                    saved_entries: 420,
                    saved_bytes: 2 * 1024 * 1024,
                    truncated_at_cap: false,
                }),
                psos_per_sec: Some(42.5),
                idle_for: Some(Duration::from_secs(4)),
            };
            let rgba = render_egui_closure_rgba(1280, 720, [11, 13, 17, 255], 0.85, |ctx| {
                theme::apply_nyxia_theme(ctx, &palette, true);
                ctx.root_ui(|ui| {
                    egui::CentralPanel::default()
                        .frame(
                            egui::Frame::NONE
                                .fill(Color32::from_rgb(11, 13, 17))
                                .inner_margin(Margin::symmetric(56, 48)),
                        )
                        .show(ui, |ui| {
                            ui.horizontal_top(|ui| {
                                ui.spacing_mut().item_spacing.x = 64.0;
                                ui.vertical(|ui| {
                                    ui.label(
                                        theme::text_badge("STARTUP PIPELINE · PRE-WARM SPLASH")
                                            .strong()
                                            .color(palette.text_muted),
                                    );
                                    ui.add_space(40.0);
                                    let _ = render_startup_pipeline_card(
                                        ui, &palette, &progress, 440.0,
                                    );
                                });
                                ui.vertical(|ui| {
                                    ui.label(
                                        theme::text_section_title("In-Game Pill States")
                                            .color(palette.text_primary),
                                    );
                                    ui.label(
                                        theme::text_caption(
                                            "Calm dark obsidian compilation pills & F3 Minimal HUD",
                                        )
                                        .color(palette.text_muted),
                                    );
                                    ui.add_space(24.0);
                                    ui.label(
                                        theme::text_caption("F3 Minimal HUD")
                                            .color(palette.text_secondary),
                                    );
                                    ui.add_space(6.0);
                                    render_perf_hud_card(
                                        ui,
                                        PerfOverlayLevel::Minimal,
                                        &palette,
                                        &hist,
                                        &snap,
                                    );
                                    ui.add_space(22.0);
                                    ui.label(
                                        theme::text_caption("Compilation Pill — Active")
                                            .color(palette.text_secondary),
                                    );
                                    ui.add_space(6.0);
                                    render_compilation_pill_card(ui, &palette, &active_pill, 0.85);
                                    ui.add_space(22.0);
                                    ui.label(
                                        theme::text_caption("Compilation Pill — Settling / Fade")
                                            .color(palette.text_secondary),
                                    );
                                    ui.add_space(6.0);
                                    render_compilation_pill_card(ui, &palette, &fading_pill, 0.85);
                                });
                            });
                        });
                });
            });
            write_png("after_startup_splash_and_pill.png", &rgba);
        }
    }
}
