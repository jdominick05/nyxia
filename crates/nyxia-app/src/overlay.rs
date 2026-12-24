//! Live startup pipeline-preparation screen, translucent `Shift+Tab` in-game overlay,
//! and corner toast notifications for the pop-out game window.

use std::time::{Duration, Instant};

use egui::{
    Align2, Area, Color32, CornerRadius, Margin, Order, RichText, ScrollArea, Sense, Stroke, Vec2,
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
}

/// Render the clean centered startup pipeline-preparation screen until the first non-black frame.
pub fn render_startup_pipeline_screen(
    ui: &mut egui::Ui,
    palette: &ThemePalette,
    progress: &StartupPipelineProgress,
) {
    let card_bg = Color32::from_rgb(12, 15, 22);
    let text_dim = Color32::from_rgb(156, 168, 186);
    let text_hi = Color32::from_rgb(238, 243, 248);
    let (headline, subtitle) = startup_screen_headline(progress.cache_load);
    let checkpoint_line = format_checkpoint_line(progress.checkpoint);

    ui.vertical_centered(|ui| {
        let avail_h = ui.available_height();
        ui.add_space((avail_h * 0.5 - 104.0).max(16.0));
        egui::Frame::NONE
            .fill(card_bg)
            .stroke(Stroke::new(1.0, palette.border_subtle))
            .corner_radius(CornerRadius::same(10))
            .inner_margin(Margin::symmetric(36, 28))
            .show(ui, |ui| {
                ui.set_min_width(340.0);
                ui.vertical_centered(|ui| {
                    ui.label(RichText::new(headline).size(19.0).strong().color(text_hi));
                    if let Some(sub) = subtitle {
                        ui.add_space(4.0);
                        ui.label(RichText::new(sub).size(12.0).monospace().color(text_dim));
                    }
                    ui.add_space(12.0);
                    ui.label(
                        RichText::new(format_psos_prepared(progress.psos_prepared))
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
                    let cache_line = if progress.cache_misses > 0 {
                        format!(
                            "Shader cache hits: {} · new compiles: {}",
                            progress.cache_hits, progress.cache_misses
                        )
                    } else {
                        format!("Shader cache hits: {}", progress.cache_hits)
                    };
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

/// Detail lines for the compilation pill, one per counter that has activity.
///
/// The prepared-PSO line is included only once a PSO has been prepared this session, and the
/// host line only once the host has created a pipeline, so a purely host-driven pill never shows
/// `+0 PSOs prepared` and a deferred pill never shows `+0 host pipelines created`. The two counts
/// are never summed.
#[must_use]
pub fn compilation_pill_detail_lines(
    psos_in_burst: u64,
    psos_total: u64,
    host_in_burst: u64,
    host_total: u64,
) -> Vec<String> {
    let mut lines = Vec::with_capacity(2);
    if psos_in_burst > 0 || psos_total > 0 {
        lines.push(format_compilation_pill_detail(psos_in_burst, psos_total));
    }
    if host_in_burst > 0 || host_total > 0 {
        lines.push(format_compilation_pill_host_detail(
            host_in_burst,
            host_total,
        ));
    }
    lines
}

/// Render the live bottom-left shader compilation pill.
///
/// Unlike [`render_toast`] it has no fixed expiry: the caller shows it for exactly as long as
/// the compilation tracker reports activity plus its idle grace. The count reflects completed
/// creations (there is no in-flight gauge), so it is labelled "prepared"/"created", never "in
/// flight". Prepared PSOs and host pipelines are shown on separate lines and never summed; the
/// host line is omitted until the host has created any pipeline (deferred pipelines).
pub(crate) fn render_compilation_pill(
    ctx: &egui::Context,
    session_id: u64,
    palette: &ThemePalette,
    pill: &CompilationPillState,
) {
    let headline = if pill.active {
        "Compiling shaders…"
    } else {
        "Shaders ready"
    };
    Area::new(egui::Id::unique(("nyxia_compilation_pill", session_id)))
        .order(Order::Tooltip)
        .interactable(false)
        .anchor(Align2::LEFT_BOTTOM, Vec2::new(16.0, -16.0))
        .show(ctx, |ui| {
            egui::Frame::NONE
                .fill(Color32::from_rgba_unmultiplied(12, 16, 22, 200))
                .stroke(Stroke::new(1.0, palette.accent))
                .corner_radius(CornerRadius::same(8))
                .inner_margin(Margin::symmetric(12, 7))
                .show(ui, |ui| {
                    ui.label(
                        RichText::new(headline)
                            .size(12.0)
                            .strong()
                            .color(Color32::from_rgb(238, 243, 248)),
                    );
                    for line in compilation_pill_detail_lines(
                        pill.psos_prepared_in_burst,
                        pill.psos_prepared_total,
                        pill.created_in_burst,
                        pill.total_created,
                    ) {
                        ui.label(RichText::new(line).size(10.5).color(palette.text_muted));
                    }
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
    fn pill_detail_lines_omit_zero_counters_and_never_sum() {
        // Host-driven pill: no `+0 PSOs prepared` line.
        assert_eq!(
            compilation_pill_detail_lines(0, 0, 3, 9),
            vec!["+3 host pipelines created \u{b7} 9 total".to_string()]
        );
        // Deferred (PSO-driven) pill: no `+0 host pipelines created` line.
        assert_eq!(
            compilation_pill_detail_lines(12, 40, 0, 0),
            vec!["+12 PSOs prepared \u{b7} 40 total".to_string()]
        );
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
        };
        let raw_input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(1280.0, 720.0),
            )),
            ..Default::default()
        };
        let mut output = ctx.run_pass(raw_input, |c| {
            c.root_ui(|ui| {
                egui::CentralPanel::default().show(ui, |ui| {
                    render_startup_pipeline_screen(ui, &palette, &progress);
                });
            });
        });
        output.textures_delta.clear();
        assert!(!output.shapes.is_empty());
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
            "PSOs prepared: 1540",
            "Host pipelines: 1200 graphics · 340 compute",
            "Shader cache hits: 500 · new compiles: 800",
            "Checkpoint saved: 300 entries (512.0 KiB)",
            "Elapsed: 01:15",
        ] {
            assert!(
                joined.contains(needle),
                "missing `{needle}` in startup screen text:\n{joined}"
            );
        }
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
