//! Live startup pipeline-preparation screen, translucent `Shift+Tab` in-game overlay,
//! and corner toast notifications for the pop-out game window.

use std::time::{Duration, Instant};

use egui::{
    Align2, Area, Color32, CornerRadius, Margin, Order, Pos2, Rect, RichText, ScrollArea, Sense,
    Stroke, Vec2,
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
        return ("Preparing graphics pipelines...", None);
    };
    match outcome.status {
        ShaderDiskCacheLoadStatus::Loaded => {
            let sub = (outcome.loaded_compiled > 0)
                .then(|| format!("Loaded {} cached shaders", outcome.loaded_compiled));
            ("Preparing graphics pipelines...", sub)
        }
        ShaderDiskCacheLoadStatus::FingerprintMismatch => (
            "Rebuilding shader cache (translator updated)...",
            Some(format!("Cache status: {}", outcome.status.as_str())),
        ),
        ShaderDiskCacheLoadStatus::Missing => (
            "Building shader cache (first launch)...",
            Some(format!("Cache status: {}", outcome.status.as_str())),
        ),
        ShaderDiskCacheLoadStatus::Corrupt
        | ShaderDiskCacheLoadStatus::VersionMismatch
        | ShaderDiskCacheLoadStatus::ChecksumMismatch
        | ShaderDiskCacheLoadStatus::Oversize
        | ShaderDiskCacheLoadStatus::ReadFailed => (
            "Rebuilding shader cache...",
            Some(format!("Cache status: {}", outcome.status.as_str())),
        ),
    }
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
    let (rect, _resp) =
        ui.allocate_exact_size(Vec2::new(width.max(1.0), height.max(1.0)), Sense::hover());
    let radius = CornerRadius::same(((height * 0.5).ceil() as u8).max(1));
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

    let card_bg = Color32::from_rgb(12, 15, 22);
    let text_dim = Color32::from_rgb(156, 168, 186);
    let text_hi = Color32::from_rgb(238, 243, 248);
    let bar_track = Color32::from_rgba_unmultiplied(156, 168, 186, 36);
    let time_secs = ui.ctx().input(|i| i.time);
    let sweep = indeterminate_sweep_span(time_secs, 0.30);

    let (headline, subtitle) = startup_screen_headline(progress.cache_load);
    let checkpoint_line = format_checkpoint_line(progress.checkpoint);
    let pso_line = match format_psos_per_sec(progress.psos_per_sec) {
        Some(rate) => format!("{} · {rate}", format_psos_prepared(progress.psos_prepared)),
        None => format_psos_prepared(progress.psos_prepared),
    };
    let cache_line = format_shader_cache_line(progress.cache_hits, progress.cache_misses);
    let idle_line = format_startup_idle_line(progress.idle_for);

    ui.vertical_centered(|ui| {
        let avail_h = ui.available_height();
        ui.add_space((avail_h * 0.5 - 118.0).max(16.0));
        egui::Frame::NONE
            .fill(card_bg)
            .stroke(Stroke::new(1.0, palette.border_subtle))
            .corner_radius(CornerRadius::same(10))
            .inner_margin(Margin::symmetric(36, 28))
            .show(ui, |ui| {
                ui.set_min_width(380.0);
                ui.vertical_centered(|ui| {
                    ui.label(RichText::new(headline).size(19.0).strong().color(text_hi));
                    if let Some(sub) = subtitle {
                        ui.add_space(4.0);
                        ui.label(RichText::new(sub).size(12.0).monospace().color(text_dim));
                    }
                    ui.add_space(12.0);
                    paint_activity_bar(ui, 320.0, 5.0, bar_track, palette.accent, Some(sweep));
                    ui.add_space(12.0);
                    ui.label(
                        RichText::new(pso_line)
                            .size(14.0)
                            .monospace()
                            .color(palette.accent_bright),
                    );
                    ui.add_space(2.0);
                    ui.label(
                        RichText::new(format_host_pipeline_counts(
                            progress.host_gfx_pipelines,
                            progress.host_compute_pipelines,
                        ))
                        .size(12.5)
                        .monospace()
                        .color(text_dim),
                    );
                    ui.add_space(8.0);
                    ui.label(
                        RichText::new(cache_line)
                            .size(12.5)
                            .monospace()
                            .color(text_dim),
                    );
                    if let Some(cp_line) = checkpoint_line {
                        ui.add_space(6.0);
                        ui.label(
                            RichText::new(cp_line)
                                .size(12.0)
                                .monospace()
                                .color(text_dim),
                        );
                    }
                    ui.add_space(6.0);
                    ui.label(
                        RichText::new(format!(
                            "Elapsed: {}",
                            format_elapsed_mm_ss(progress.elapsed)
                        ))
                        .size(12.5)
                        .monospace()
                        .color(text_dim),
                    );
                    if let Some(idle_text) = idle_line {
                        ui.add_space(6.0);
                        ui.label(
                            RichText::new(idle_text)
                                .size(11.5)
                                .monospace()
                                .color(Color32::from_rgb(184, 194, 210)),
                        );
                    }
                });
            });
    });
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
            Color32::from_rgba_unmultiplied(0, 0, 0, 178),
        );
    });

    Area::new(egui::Id::unique(("nyxia_overlay_panel", params.session_id)))
        .order(Order::Foreground)
        .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
        .show(ctx, |ui| {
            let max_w = (screen.width() - 48.0).clamp(320.0, 560.0);
            let max_h = (screen.height() - 48.0).clamp(280.0, 680.0);
            egui::Frame::NONE
                .fill(Color32::from_rgba_unmultiplied(15, 19, 27, 242))
                .stroke(Stroke::new(1.0, palette.border))
                .corner_radius(CornerRadius::same(12))
                .inner_margin(Margin::symmetric(24, 20))
                .show(ui, |ui| {
                    ui.set_min_width(max_w.min(440.0));
                    ui.set_max_width(max_w);
                    ui.set_max_height(max_h);

                    // Header row
                    ui.horizontal(|ui| {
                        if state.page != OverlayPage::Menu
                            && ui
                                .add(theme::animated_button("← Back", palette).small())
                                .clicked()
                        {
                            state.page = OverlayPage::Menu;
                        }
                        ui.vertical(|ui| {
                            ui.label(
                                RichText::new(params.title_name)
                                    .size(16.0)
                                    .strong()
                                    .color(Color32::from_rgb(240, 244, 248)),
                            );
                            let sub = match state.page {
                                OverlayPage::Menu => {
                                    format!("{} · Shift+Tab or Esc to resume", params.adapter_name)
                                }
                                OverlayPage::Display => "Display settings".to_string(),
                                OverlayPage::Graphics => "Graphics settings".to_string(),
                                OverlayPage::Audio => "Audio settings".to_string(),
                                OverlayPage::Controller => "Controller settings".to_string(),
                                OverlayPage::Performance => "Performance monitoring".to_string(),
                            };
                            ui.label(
                                RichText::new(sub)
                                    .size(11.5)
                                    .color(Color32::from_rgb(160, 174, 194)),
                            );
                        });
                    });
                    ui.add_space(10.0);
                    ui.separator();
                    ui.add_space(10.0);

                    ScrollArea::vertical()
                        .id_salt(("nyxia_overlay_scroll", params.session_id, state.page as u8))
                        .auto_shrink([false, true])
                        .show(ui, |ui| match state.page {
                            OverlayPage::Menu => {
                                render_menu_page(ui, palette, state, params, &mut action);
                            }
                            OverlayPage::Display => {
                                render_display_page(ui, palette, params, &mut action);
                            }
                            OverlayPage::Graphics => {
                                render_graphics_page(ui, palette, params, &mut action);
                            }
                            OverlayPage::Audio => {
                                render_audio_page(ui, palette, params, &mut action);
                            }
                            OverlayPage::Controller => {
                                render_controller_page(ui, palette, params);
                            }
                            OverlayPage::Performance => {
                                render_performance_page(ui, palette, params, &mut action);
                            }
                        });
                });
        });

    action
}

fn menu_button<'a>(
    label: &'a str,
    variant: ButtonVariant,
    palette: &'a ThemePalette,
) -> AnimatedButton<'a> {
    AnimatedButton::new(RichText::new(label).size(13.0).strong(), variant, palette)
        .min_size(Vec2::new(260.0, 32.0))
}

fn render_menu_page(
    ui: &mut egui::Ui,
    palette: &ThemePalette,
    state: &mut OverlayState,
    params: &OverlayParams<'_>,
    action: &mut OverlayAction,
) {
    ui.vertical_centered_justified(|ui| {
        if ui
            .add(menu_button("Resume", ButtonVariant::Accent, palette))
            .clicked()
        {
            action.resume = true;
        }
        ui.add_space(4.0);

        if params.can_pause {
            let pause_label = if params.is_paused {
                "Resume emulation"
            } else {
                "Pause emulation"
            };
            if ui
                .add(menu_button(pause_label, ButtonVariant::Standard, palette))
                .clicked()
            {
                action.toggle_pause = true;
            }
        } else {
            ui.add_enabled(
                false,
                menu_button(
                    "Pause unsupported for live guest",
                    ButtonVariant::Standard,
                    palette,
                ),
            );
        }

        ui.add_space(8.0);
        if ui
            .add(menu_button(
                "Display settings",
                ButtonVariant::Standard,
                palette,
            ))
            .clicked()
        {
            state.page = OverlayPage::Display;
        }
        if ui
            .add(menu_button(
                "Graphics settings",
                ButtonVariant::Standard,
                palette,
            ))
            .clicked()
        {
            state.page = OverlayPage::Graphics;
        }
        if ui
            .add(menu_button(
                "Audio settings",
                ButtonVariant::Standard,
                palette,
            ))
            .clicked()
        {
            state.page = OverlayPage::Audio;
        }
        if ui
            .add(menu_button(
                "Controller settings",
                ButtonVariant::Standard,
                palette,
            ))
            .clicked()
        {
            state.page = OverlayPage::Controller;
        }
        if ui
            .add(menu_button(
                "Performance monitoring",
                ButtonVariant::Standard,
                palette,
            ))
            .clicked()
        {
            state.page = OverlayPage::Performance;
        }
        ui.add_space(4.0);
        if ui
            .add(menu_button(
                "Take screenshot (F12)",
                ButtonVariant::Standard,
                palette,
            ))
            .clicked()
        {
            action.take_screenshot = true;
        }
        ui.add_space(8.0);
        if ui
            .add(menu_button(
                "Restart title",
                ButtonVariant::Standard,
                palette,
            ))
            .clicked()
        {
            action.restart_title = true;
        }
        if ui
            .add(menu_button(
                "Return to library",
                ButtonVariant::Danger,
                palette,
            ))
            .clicked()
        {
            action.return_to_library = true;
        }
    });
}

fn render_display_page(
    ui: &mut egui::Ui,
    palette: &ThemePalette,
    params: &OverlayParams<'_>,
    action: &mut OverlayAction,
) {
    let mut fs = params.fullscreen;
    if ui
        .checkbox(&mut fs, "Borderless fullscreen (Alt+Enter / F11)")
        .changed()
    {
        action.toggle_fullscreen = true;
    }
    ui.add_space(4.0);
    let mut aspect = params.preserve_aspect_ratio;
    if ui
        .checkbox(
            &mut aspect,
            "Preserve guest aspect ratio (black letterboxing)",
        )
        .changed()
    {
        action.toggle_preserve_aspect = true;
    }
    ui.add_space(4.0);
    let mut on_top = params.always_on_top;
    if ui.checkbox(&mut on_top, "Always on top").changed() {
        action.toggle_always_on_top = true;
    }
    ui.add_space(4.0);
    let mut native_present = params.native_vulkan_present_enabled;
    if ui
        .checkbox(
            &mut native_present,
            "Native Vulkan swapchain presentation (zero readback on Windows)",
        )
        .changed()
    {
        action.toggle_native_vulkan_present = true;
    }
    ui.add_space(4.0);
    let mut pill = params.show_compilation_indicator;
    if ui
        .checkbox(&mut pill, "Show shader compilation indicator (in-game)")
        .changed()
    {
        action.toggle_compilation_indicator = true;
    }
    ui.label(
        RichText::new(format!("Status: {}", params.native_present_status.label()))
            .size(11.0)
            .color(if params.native_present_status.is_native_active() {
                palette.badge_ok_fg
            } else {
                palette.text_muted
            }),
    );
    ui.add_space(10.0);
    ui.separator();
    ui.add_space(8.0);
    ui.label(
        RichText::new("Mouse Capture")
            .size(12.5)
            .strong()
            .color(palette.text_primary),
    );
    let mut cap = params.mouse_capture_enabled;
    if ui
        .checkbox(&mut cap, "Capture cursor inside game window when focused")
        .changed()
    {
        action.toggle_mouse_capture = true;
    }
    let cap_status = if params.mouse_captured {
        "Active (Shift+Tab always releases)"
    } else if params.mouse_capture_enabled {
        "Armed — click game surface to capture (Shift+Tab always releases)"
    } else {
        "Disabled"
    };
    ui.label(
        RichText::new(cap_status)
            .size(11.0)
            .color(palette.text_muted),
    );
    ui.add_space(6.0);
    ui.label(
        RichText::new("Release shortcut:")
            .size(11.5)
            .color(palette.text_secondary),
    );
    ui.horizontal_wrapped(|ui| {
        for sc in MouseReleaseShortcut::ALL {
            let selected = params.mouse_release_shortcut == sc;
            let btn = theme::animated_pill_button(sc.label(), selected, palette).small();
            if ui.add(btn).clicked() && !selected {
                action.new_mouse_release_shortcut = Some(sc);
            }
        }
    });
}

fn render_graphics_page(
    ui: &mut egui::Ui,
    palette: &ThemePalette,
    params: &OverlayParams<'_>,
    action: &mut OverlayAction,
) {
    ui.label(
        RichText::new("Frame Pacing / VSync")
            .size(12.5)
            .strong()
            .color(palette.text_primary),
    );
    ui.horizontal_wrapped(|ui| {
        for cap in FrameCapMode::ALL {
            let selected = params.frame_cap_mode == cap;
            let btn = theme::animated_pill_button(cap.label(), selected, palette).small();
            if ui.add(btn).clicked() && !selected {
                action.new_frame_cap = Some(cap);
            }
        }
    });

    ui.add_space(10.0);
    ui.label(
        RichText::new("Upscaling")
            .size(12.5)
            .strong()
            .color(palette.text_primary),
    );
    ui.horizontal_wrapped(|ui| {
        for backend in UpscalerBackend::ALL {
            let selected = params.upscaler_backend == backend;
            let btn = theme::animated_pill_button(backend.label(), selected, palette).small();
            if ui.add(btn).clicked() && !selected {
                action.new_upscaler_backend = Some(backend);
            }
        }
    });
    ui.add_space(4.0);
    ui.horizontal_wrapped(|ui| {
        for q in UpscalerQuality::ALL {
            let selected = params.upscaler_quality == q;
            let btn = theme::animated_pill_button(q.label(), selected, palette).small();
            if ui.add(btn).clicked() && !selected {
                action.new_upscaler_quality = Some(q);
            }
        }
    });
    ui.add_space(4.0);
    let mut sharp = params.upscaler_sharpness;
    if ui
        .add(egui::Slider::new(&mut sharp, 0.0..=1.0).text("Sharpness"))
        .changed()
    {
        action.new_upscaler_sharpness = Some(sharp);
    }

    if let Some(active_page) = params.bench_active_page {
        ui.add_space(10.0);
        ui.separator();
        ui.add_space(8.0);
        ui.label(
            RichText::new(format!("Capability Bench — {}", active_page.title()))
                .size(12.5)
                .strong()
                .color(palette.text_primary),
        );
        ui.horizontal_wrapped(|ui| {
            for page in BenchPage::ALL {
                let selected = active_page == page;
                let btn =
                    theme::animated_pill_button(page.short_label(), selected, palette).small();
                if ui.add(btn).clicked() && !selected {
                    action.select_bench_page = Some(page);
                }
            }
        });
        ui.add_space(6.0);
        ui.horizontal_wrapped(|ui| {
            let run_label = if params.bench_report_running {
                "Running All 10..."
            } else {
                "Run All 10 & Copy Report"
            };
            if ui
                .add_enabled(
                    !params.bench_report_running,
                    theme::animated_accent_button(run_label, palette).small(),
                )
                .clicked()
            {
                action.run_bench_report = true;
            }
            if ui
                .add(theme::animated_button("Open Hardware Issue", palette).small())
                .clicked()
            {
                action.open_hardware_issue = true;
            }
        });
        if let Some(status) = params.bench_report_status {
            let (msg, color) = match status {
                Ok(m) => (m.as_str(), palette.badge_ok_fg),
                Err(e) => (e.as_str(), palette.badge_warn_fg),
            };
            ui.label(RichText::new(msg).size(11.0).color(color));
        }
        if let Some(issue_status) = params.open_issue_status {
            let (msg, color) = match issue_status {
                Ok(m) => (m.as_str(), palette.badge_ok_fg),
                Err(e) => (e.as_str(), palette.badge_warn_fg),
            };
            ui.label(RichText::new(msg).size(11.0).color(color));
        }
        if let Some(report) = params.bench_report {
            ui.add_space(4.0);
            ui.label(
                RichText::new(format!(
                    "{} ({} / {}) — {} page(s)",
                    report.adapter_name,
                    report.os,
                    report.arch,
                    report.pages.len()
                ))
                .size(11.0)
                .color(palette.text_secondary),
            );
        }
    }

    ui.add_space(10.0);
    ui.separator();
    ui.add_space(6.0);
    let log_label = if params.show_runtime_logs {
        "Hide HLE Logs"
    } else {
        "Show HLE Logs"
    };
    if ui
        .add(theme::animated_button(log_label, palette).small())
        .clicked()
    {
        action.toggle_logs = true;
    }
    if params.show_runtime_logs {
        ui.add_space(4.0);
        ScrollArea::vertical()
            .id_salt(("nyxia_overlay_logs", params.session_id))
            .max_height(140.0)
            .show(ui, |ui| {
                for line in params.logs_snapshot {
                    ui.label(
                        RichText::new(line)
                            .size(10.5)
                            .monospace()
                            .color(palette.text_secondary),
                    );
                }
            });
    }
}

fn render_audio_page(
    ui: &mut egui::Ui,
    palette: &ThemePalette,
    params: &OverlayParams<'_>,
    action: &mut OverlayAction,
) {
    let mut muted = params.audio_muted;
    if ui.checkbox(&mut muted, "Mute host audio output").changed() {
        action.new_audio_muted = Some(muted);
    }
    ui.add_space(8.0);
    let mut vol_pct = (params.audio_volume * 100.0).round().clamp(0.0, 100.0);
    if ui
        .add(
            egui::Slider::new(&mut vol_pct, 0.0..=100.0)
                .suffix("%")
                .text("Master volume"),
        )
        .changed()
    {
        action.new_audio_volume = Some((vol_pct / 100.0).clamp(0.0, 1.0));
    }
    if !params.has_audio {
        ui.add_space(6.0);
        ui.label(
            RichText::new(
                "No active audio stream for this session — settings are saved for future sessions.",
            )
            .size(11.0)
            .color(palette.text_muted),
        );
    }
}

fn render_controller_page(ui: &mut egui::Ui, palette: &ThemePalette, params: &OverlayParams<'_>) {
    let connected_count = params.hw_slots.iter().filter(|s| s.connected).count();
    ui.label(
        RichText::new(if connected_count == 0 {
            "No physical controllers detected — keyboard fallback active"
        } else if connected_count == 1 {
            "1 controller connected (hot-plug active)"
        } else {
            "Multiple controllers connected (hot-plug active)"
        })
        .size(12.5)
        .strong()
        .color(palette.text_primary),
    );
    ui.add_space(8.0);
    for (idx, slot) in params.hw_slots.iter().enumerate() {
        ui.horizontal(|ui| {
            let status = if slot.connected {
                "Connected"
            } else {
                "Disconnected"
            };
            ui.label(
                RichText::new(format!("Controller Slot {}", idx + 1))
                    .size(12.0)
                    .color(palette.text_secondary),
            );
            theme::pill_badge(
                ui,
                status,
                if slot.connected {
                    palette.badge_ok_bg
                } else {
                    palette.bg_card_elevated
                },
                if slot.connected {
                    palette.badge_ok_fg
                } else {
                    palette.text_muted
                },
                if slot.connected {
                    palette.accent
                } else {
                    palette.border_subtle
                },
            );
        });
    }
    ui.add_space(10.0);
    ui.separator();
    ui.add_space(8.0);
    ui.label(
        RichText::new(format!(
            "Keyboard Controls ({})",
            params.input_mapping.preset.label()
        ))
        .size(12.5)
        .strong()
        .color(palette.text_primary),
    );
    ui.add_space(4.0);
    egui::Grid::new(("nyxia_overlay_kb_controls", params.session_id))
        .num_columns(2)
        .spacing([18.0, 4.0])
        .striped(true)
        .show(ui, |ui| {
            for (control, keys) in params.input_mapping.overlay_binding_rows() {
                ui.label(
                    RichText::new(control)
                        .size(11.5)
                        .color(palette.text_secondary),
                );
                ui.label(
                    RichText::new(keys)
                        .size(11.5)
                        .monospace()
                        .color(palette.text_primary),
                );
                ui.end_row();
            }
        });
    ui.add_space(8.0);
    ui.label(
        RichText::new(
            "Hotkeys: Shift+Tab = Overlay · Alt+Enter / F11 = Fullscreen · F3 = Perf HUD · F12 = Screenshot",
        )
        .size(11.0)
        .color(palette.text_muted),
    );
}

fn render_performance_page(
    ui: &mut egui::Ui,
    palette: &ThemePalette,
    params: &OverlayParams<'_>,
    action: &mut OverlayAction,
) {
    ui.label(
        RichText::new("Performance HUD tier (press F3 in-game to cycle):")
            .size(12.5)
            .color(palette.text_secondary),
    );
    ui.add_space(8.0);
    ui.horizontal_wrapped(|ui| {
        for tier in PerfOverlayLevel::ALL {
            let selected = params.perf_level == tier;
            let btn = theme::animated_pill_button(tier.label(), selected, palette);
            if ui.add(btn).clicked() && !selected {
                action.new_perf_level = Some(tier);
            }
        }
    });
    ui.add_space(10.0);
    let desc = match params.perf_level {
        PerfOverlayLevel::Off => "Overlay hidden.",
        PerfOverlayLevel::Minimal => "FPS and frame time (ms).",
        PerfOverlayLevel::Detailed => {
            "FPS, 1% lows, frametime sparkline, CPU/GPU times, GPU/host memory, and RAM."
        }
        PerfOverlayLevel::Developer => {
            "Everything in Detailed plus draw/dispatch counts, live pipelines, shader cache stats, resources, errors, shader fallbacks, and build hashes."
        }
    };
    ui.label(RichText::new(desc).size(11.5).color(palette.text_muted));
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
    let border = if toast.is_error {
        palette.danger
    } else {
        palette.accent
    };
    let fg = if toast.is_error {
        palette.badge_warn_fg
    } else {
        Color32::from_rgb(238, 243, 248)
    };
    Area::new(egui::Id::unique(("nyxia_toast", session_id)))
        .order(Order::Tooltip)
        .interactable(false)
        .anchor(Align2::RIGHT_BOTTOM, Vec2::new(-16.0, -16.0))
        .show(ctx, |ui| {
            egui::Frame::NONE
                .fill(Color32::from_rgba_unmultiplied(12, 16, 22, 232))
                .stroke(Stroke::new(1.0, border))
                .corner_radius(CornerRadius::same(8))
                .inner_margin(Margin::symmetric(14, 9))
                .show(ui, |ui| {
                    ui.label(RichText::new(&toast.message).size(12.0).color(fg));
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
pub(crate) fn render_compilation_pill(
    ctx: &egui::Context,
    session_id: u64,
    palette: &ThemePalette,
    pill: &CompilationPillState,
) {
    let alpha = pill.fade_alpha.clamp(0.0, 1.0);
    if alpha <= 0.0 {
        return;
    }

    let time_secs = ctx.input(|i| i.time);
    let fill_base = Color32::from_rgba_unmultiplied(12, 16, 22, 208);
    let border_base = palette.accent;
    let headline_base = Color32::from_rgb(238, 243, 248);
    let detail_base = Color32::from_rgb(156, 168, 186);
    let bar_fill_base = palette.accent;
    let bar_track_base = Color32::from_rgba_unmultiplied(156, 168, 186, 40);

    let fill = scale_color_alpha(fill_base, alpha);
    let border = scale_color_alpha(border_base, alpha);
    let headline_color = scale_color_alpha(headline_base, alpha);
    let detail_color = scale_color_alpha(detail_base, alpha);
    let bar_fill = scale_color_alpha(bar_fill_base, alpha);
    let bar_track = scale_color_alpha(bar_track_base, alpha);

    let pulse = 0.55 + 0.45 * (0.5 + 0.5 * (time_secs * 5.0).sin()) as f32;
    let dot_color = scale_color_alpha(palette.accent_bright, alpha * pulse);
    let rate_color = scale_color_alpha(palette.accent_bright, alpha);
    let headline = "Compiling shaders…";
    let rate_suffix = if pill.active {
        format_pill_rate_suffix(pill.psos_per_sec)
    } else {
        None
    };
    let sweep = Some(indeterminate_sweep_span(time_secs, 0.34));

    Area::new(egui::Id::unique(("nyxia_compilation_pill", session_id)))
        .order(Order::Tooltip)
        .interactable(false)
        .anchor(Align2::LEFT_BOTTOM, Vec2::new(16.0, -16.0))
        .show(ctx, |ui| {
            egui::Frame::NONE
                .fill(fill)
                .stroke(Stroke::new(1.0, border))
                .corner_radius(CornerRadius::same(8))
                .inner_margin(Margin::symmetric(12, 7))
                .show(ui, |ui| {
                    ui.set_min_width(COMPILATION_PILL_MIN_WIDTH);
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 6.0;
                        let (dot_rect, _) =
                            ui.allocate_exact_size(Vec2::splat(8.0), Sense::hover());
                        ui.painter()
                            .circle_filled(dot_rect.center(), 3.5, dot_color);
                        ui.label(
                            RichText::new(headline)
                                .size(12.0)
                                .strong()
                                .color(headline_color),
                        );
                        if let Some(rate) = rate_suffix {
                            ui.label(RichText::new(rate).size(11.0).monospace().color(rate_color));
                        }
                    });
                    for line in compilation_pill_detail_lines(
                        pill.psos_prepared_in_burst,
                        pill.psos_prepared_total,
                        pill.created_in_burst,
                        pill.total_created,
                    ) {
                        ui.label(
                            RichText::new(line)
                                .size(10.5)
                                .monospace()
                                .color(detail_color),
                        );
                    }
                    ui.add_space(4.0);
                    let bar_width = ui.min_rect().width().max(COMPILATION_PILL_MIN_WIDTH);
                    paint_activity_bar(ui, bar_width, 3.0, bar_track, bar_fill, sweep);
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
            file_bytes: 0,
        };

        assert_eq!(
            startup_screen_headline(None),
            ("Preparing graphics pipelines...", None)
        );
        assert_eq!(
            startup_screen_headline(Some(load(ShaderDiskCacheLoadStatus::Loaded, 0))),
            ("Preparing graphics pipelines...", None)
        );
        assert_eq!(
            startup_screen_headline(Some(load(ShaderDiskCacheLoadStatus::Loaded, 128))),
            (
                "Preparing graphics pipelines...",
                Some("Loaded 128 cached shaders".to_string())
            )
        );
        let (fp_head, fp_sub) = startup_screen_headline(Some(load(
            ShaderDiskCacheLoadStatus::FingerprintMismatch,
            0,
        )));
        assert_eq!(fp_head, "Rebuilding shader cache (translator updated)...");
        assert_eq!(
            fp_sub.as_deref(),
            Some("Cache status: fingerprint_mismatch")
        );

        let (miss_head, miss_sub) =
            startup_screen_headline(Some(load(ShaderDiskCacheLoadStatus::Missing, 0)));
        assert_eq!(miss_head, "Building shader cache (first launch)...");
        assert_eq!(miss_sub.as_deref(), Some("Cache status: missing"));

        for status in [
            ShaderDiskCacheLoadStatus::Corrupt,
            ShaderDiskCacheLoadStatus::VersionMismatch,
            ShaderDiskCacheLoadStatus::ChecksumMismatch,
            ShaderDiskCacheLoadStatus::Oversize,
            ShaderDiskCacheLoadStatus::ReadFailed,
        ] {
            let (head, sub) = startup_screen_headline(Some(load(status, 0)));
            assert_eq!(head, "Rebuilding shader cache...", "{status:?}");
            assert_eq!(
                sub.as_deref(),
                Some(format!("Cache status: {}", status.as_str()).as_str()),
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
            if let egui::Shape::Text(t) = &clipped.shape {
                texts.push(t.galley.job.text.clone());
            }
        }
        let joined = texts.join("\n");
        for needle in [
            "Rebuilding shader cache (translator updated)...",
            "Cache status: fingerprint_mismatch",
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
}
