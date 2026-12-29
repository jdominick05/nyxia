use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use egui::{
    Color32, ColorImage, CursorGrab, Image, Key, Margin, ScrollArea, ViewportBuilder,
    ViewportCommand, WindowLevel,
};
use nyxia_d3d12::dxgi::FrameSink;
use nyxia_d3d12::frame_cost;
use nyxia_d3d12::fssm_emit_counters;
use nyxia_d3d12::trace::snapshot_gpu_execution_milestones;
use nyxia_os::{GamepadState, MAX_GAMEPAD_SLOTS};

use crate::artwork;
use crate::bench::BenchPage;
use crate::config::GameWindowConfig;
use crate::native_surface::{
    PendingScreenshot, PendingSurfaceDestroy, ReadbackGateInputs, compute_surface_sync_plan,
    evaluate_native_present_gate,
};
use crate::overlay::{
    self, OverlayParams, StartupPipelineProgress, ToastNotification, render_compilation_pill,
    render_in_game_overlay, render_startup_pipeline_screen, render_toast,
};
use crate::perf_hud::{
    PerfHudSnapshot, fssm_counters_delta, query_memory_snapshot, render_perf_hud,
};
use crate::runtime::{LaunchSession, RuntimeState};
use crate::theme::{self, ThemePalette};
use crate::ui::{TitleWindowSession, open_external_https_url};
use crate::unified_overlay::UnifiedOverlayInputs;
use crate::upscale::{FrameCapMode, UpscalerBackend, UpscalerQuality};
use crate::version;

use super::launch::{finalize_cli_launch_on_close, write_running_launch_summary};
use super::pill::{
    compilation_pill_visible, should_represent_native_overlay, should_show_startup_screen,
};
use super::state::{
    BTN_LEFT_SHOULDER, BTN_RIGHT_SHOULDER, LaunchTarget, compute_aspect_letterbox_rect,
    keyboard_to_gamepad_state_suppressed, mouse_release_shortcut_pressed, resolve_screenshots_dir,
    resolve_slot0_gamepad_input, save_frame_screenshot_atomic,
};

/// Outcome returned by [`show_launch_viewports`] so `NyxiaApp` can apply config changes,
/// close stopped sessions, defer Win32 `HWND` destruction until teardown completes, and
/// relaunch restarted titles cleanly.
#[derive(Default)]
pub struct LaunchViewportOutcome {
    pub to_remove: Vec<usize>,
    pub restart_targets: Vec<LaunchTarget>,
    pub pending_destroys: Vec<PendingSurfaceDestroy>,
    pub config_dirty: bool,
    pub exit_app: bool,
}

/// Shared config/context bundle passed to [`show_launch_viewports`].
pub struct LaunchViewportEnv<'a> {
    pub palette: &'a ThemePalette,
    pub selected_device: usize,
    pub upscaler_backend: &'a mut UpscalerBackend,
    pub upscaler_quality: &'a mut UpscalerQuality,
    pub upscaler_sharpness: &'a mut f32,
    pub frame_cap_mode: &'a mut FrameCapMode,
    pub game_window_cfg: &'a mut GameWindowConfig,
    pub hw_slots: &'a [GamepadState; MAX_GAMEPAD_SLOTS],
}

/// Whether a `*_EXIT_AFTER_CAPTURE` request should close this window and exit the app.
///
/// Only `--launch` sessions qualify, and a plain stop (such as a guest exit) never does.
pub(super) fn capture_exit_requested(is_cli_launch: bool, frame_sink: &FrameSink) -> bool {
    is_cli_launch && frame_sink.is_exit_requested()
}

/// Whether tearing a title window down ends the whole process: a `--launch` window that is
/// closed, timed out or done capturing. Going back to the library and restarting do not.
pub(super) const fn closes_the_process(
    is_cli_launch: bool,
    timed_out: bool,
    capture_exit: bool,
    return_to_library: bool,
    restart_title: bool,
) -> bool {
    is_cli_launch && (timed_out || capture_exit || !(return_to_library || restart_title))
}

/// Why the window of a title is being torn down, for the line the session stop prints.
pub(super) const fn stop_reason(
    capture_exit: bool,
    timed_out: bool,
    restart_title: bool,
    return_to_library: bool,
) -> &'static str {
    if capture_exit {
        "capture_exit"
    } else if timed_out {
        "timeout"
    } else if restart_title {
        "restart_title"
    } else if return_to_library {
        "return_to_library"
    } else {
        "window_close"
    }
}

/// Whether the UI thread should copy a newer readback frame out of [`FrameSink`] and upload it to
/// `egui`'s viewport texture.
///
/// While the native Vulkan surface covers the viewport, `egui`'s frame texture is hidden; skip
/// cloning and uploading full frames unless a screenshot is pending.
#[must_use]
pub(super) const fn should_upload_viewport_frame(
    show_native_surface: bool,
    screenshot_pending: bool,
) -> bool {
    !show_native_surface || screenshot_pending
}

/// Poll [`FrameSink`] for a newer readback frame and invoke `upload` when `egui` needs it.
///
/// Returns `true` only when a newer frame was taken and handed to `upload`. When
/// [`should_upload_viewport_frame`] is `false`, skips locking/cloning `FrameSink` and leaves
/// `last_frame_index` unchanged so leaving native mode uploads the latest frame immediately.
pub(super) fn poll_viewport_frame_upload(
    frame_sink: &FrameSink,
    last_frame_index: &mut Option<u64>,
    show_native_surface: bool,
    screenshot_pending: bool,
    upload: impl FnOnce(nyxia_d3d12::dxgi::PresentedFrame),
) -> bool {
    if !should_upload_viewport_frame(show_native_surface, screenshot_pending) {
        return false;
    }
    // The pixels are copied only when there is a new frame: an unchanged one is 33 MB at 4K.
    let latest_index = frame_sink.latest_frame_index();
    let _copy_cost = (latest_index != *last_frame_index)
        .then(|| frame_cost::scope(frame_cost::Category::Readback));
    let Some(frame) = frame_sink.latest_frame_if_newer(*last_frame_index) else {
        return false;
    };
    *last_frame_index = Some(frame.frame_index);
    upload(frame);
    true
}

/// Render all popped-out game window viewports with chrome-free surfaces, overlays, and HUDs.
pub fn show_launch_viewports(
    ctx: &egui::Context,
    title_windows: &mut [TitleWindowSession],
    mut env: LaunchViewportEnv<'_>,
) -> LaunchViewportOutcome {
    let mut outcome = LaunchViewportOutcome::default();
    if title_windows.is_empty() {
        return outcome;
    }

    let icon = Arc::new(artwork::build_nx_window_icon(env.palette));
    let single_window = title_windows.len() == 1;
    // All in-game viewport surfaces (Shift+Tab overlay, F3 HUD, startup screen, compilation pill,
    // toast, and native overlay layers) render over dark backdrops, so derive the paired dark
    // palette even when the launcher is using a Light theme.
    let overlay_palette = env.palette.for_dark_overlay();
    let palette = &overlay_palette;
    let mut claimed_parents: Vec<usize> = title_windows
        .iter()
        .filter_map(|w| w.native_surface.as_ref()?.parent_hwnd())
        .collect();

    for (idx, win) in title_windows.iter_mut().enumerate() {
        let mut close_requested = false;
        let mut timed_out = false;
        let mut capture_exit = false;
        let mut return_to_library = false;
        let mut restart_title = false;
        let vp_title = format!("Nyxia — {}", win.session.title_name);
        let mut builder = ViewportBuilder::default()
            .with_title(vp_title)
            .with_inner_size(win.game_window.initial_size)
            .with_min_inner_size([560.0, 360.0])
            .with_icon(Arc::clone(&icon));
        if let Some(pos) = win.game_window.initial_pos {
            builder = builder.with_position(pos);
        }
        if win.game_window.always_on_top {
            builder = builder.with_window_level(WindowLevel::AlwaysOnTop);
        }

        ctx.show_viewport_immediate(win.viewport_id, builder, |vp_ctx, _class| {
            theme::apply_nyxia_theme(vp_ctx, palette, false);
            if *env.frame_cap_mode == FrameCapMode::Uncapped {
                vp_ctx.request_repaint();
            } else {
                vp_ctx.request_repaint_after(Duration::from_millis(8));
            }
            if let Some(ms) = win.launch_cli.as_ref().and_then(|c| c.timeout_ms) {
                let remaining = Duration::from_millis(ms)
                    .saturating_sub(win.session.session_started_at().elapsed());
                if remaining.is_zero() {
                    close_requested = true;
                    timed_out = true;
                } else {
                    vp_ctx.request_repaint_after(remaining.min(Duration::from_millis(25)));
                }
            }
            write_running_launch_summary(win);
            if capture_exit_requested(win.launch_cli.is_some(), &win.session.frame_sink) {
                close_requested = true;
                capture_exit = true;
                // The capture ended the run, even if the deadline has also passed since.
                timed_out = false;
            }

            // Record window geometry while windowed (not fullscreen)
            let vp_info = vp_ctx.input(|i| i.viewport().clone());
            if vp_info.close_requested() {
                close_requested = true;
            }
            if !win.game_window.fullscreen
                && let Some(inner) = vp_info.inner_rect
                && inner.width() >= 560.0
                && inner.height() >= 360.0
            {
                let pos = vp_info.outer_rect.map_or(inner.min, |r| r.min);
                win.game_window.last_window_rect = Some([pos.x, pos.y, inner.width(), inner.height()]);
            }

            // Poll background Hardware Report runner if active
            if let Some(rx) = &win.bench_report_rx
                && let Ok(res) = rx.try_recv()
            {
                win.bench_report_running = false;
                win.bench_report_rx = None;
                let _ = win.session.set_paused(false);
                match res {
                    Ok(report) => {
                        let md = report.to_markdown();
                        let copied = arboard::Clipboard::new()
                            .and_then(|mut cb| cb.set_text(md.clone()))
                            .is_ok();
                        vp_ctx.copy_text(md);
                        win.bench_report = Some(report);
                        let msg = if copied {
                            "Hardware report copied to clipboard!".to_string()
                        } else {
                            "Hardware report generated (click Copy if clipboard blocked)".to_string()
                        };
                        win.game_window.toast = Some(ToastNotification::new(
                            msg.clone(),
                            false,
                            Instant::now(),
                        ));
                        win.bench_report_status = Some(Ok(msg));
                    }
                    Err(err) => {
                        win.game_window.toast = Some(ToastNotification::new(
                            format!("Hardware report failed: {err}"),
                            true,
                            Instant::now(),
                        ));
                        win.bench_report_status = Some(Err(err));
                    }
                }
            }

            // Hotkeys & keyboard forwarding
            let vp_focused = vp_ctx.input(|i| i.focused);
            let mut kb_state = GamepadState {
                connected: true,
                ..Default::default()
            };
            let mut direct_page: Option<BenchPage> = None;
            let mut take_screenshot_now = false;
            if vp_focused {
                vp_ctx.input(|i| {
                    let overlay_was_open = win.game_window.overlay.open;
                    win.game_window.suppressed_hotkey_keys.release_inactive(i);

                    // Shift+Tab toggles translucent overlay and ALWAYS releases mouse capture.
                    let shift_tab_fired = i.modifiers.shift && i.key_pressed(Key::Tab);
                    if shift_tab_fired {
                        win.game_window.overlay.toggle();
                        if win.game_window.overlay.open {
                            win.game_window.mouse_captured = false;
                        }
                    }

                    // Escape closes overlay when open (never hard-stops live game sessions).
                    let escape_closed_overlay =
                        i.key_pressed(Key::Escape) && win.game_window.overlay.open;
                    if escape_closed_overlay {
                        win.game_window.overlay.close();
                    }

                    // Alt+Enter or F11 toggles borderless fullscreen.
                    let alt_enter_fired = i.modifiers.alt && i.key_pressed(Key::Enter);
                    if i.key_pressed(Key::F11) || alt_enter_fired {
                        win.game_window.fullscreen = !win.game_window.fullscreen;
                        env.game_window_cfg.borderless_fullscreen = win.game_window.fullscreen;
                        outcome.config_dirty = true;
                    }

                    let overlay_closed_this_frame =
                        overlay_was_open && !win.game_window.overlay.open;
                    win.game_window
                        .suppressed_hotkey_keys
                        .latch_from_transition(
                            i,
                            shift_tab_fired,
                            escape_closed_overlay,
                            alt_enter_fired,
                            overlay_closed_this_frame,
                        );

                    // F3 cycles performance HUD tier.
                    if i.key_pressed(Key::F3) {
                        env.game_window_cfg.perf_overlay = env.game_window_cfg.perf_overlay.cycle();
                        outcome.config_dirty = true;
                    }

                    // F12 captures native-resolution PNG screenshot atomically.
                    if i.key_pressed(Key::F12) {
                        take_screenshot_now = true;
                    }

                    // Configured mouse-capture release shortcut.
                    if win.game_window.mouse_captured
                        && mouse_release_shortcut_pressed(
                            env.game_window_cfg.mouse_release_shortcut,
                            i,
                        )
                    {
                        win.game_window.mouse_captured = false;
                    }

                    // Forward gameplay keys only when overlay was and remains closed so closing
                    // with Escape or opening with Shift+Tab never leaks into guest input.
                    if !overlay_was_open && !win.game_window.overlay.open {
                        if win.session.bench_settings.is_some() {
                            if i.key_pressed(Key::Num1) {
                                direct_page = Some(BenchPage::Compute);
                            } else if i.key_pressed(Key::Num2) {
                                direct_page = Some(BenchPage::Raster3d);
                            } else if i.key_pressed(Key::Num3) {
                                direct_page = Some(BenchPage::Textures);
                            } else if i.key_pressed(Key::Num4) {
                                direct_page = Some(BenchPage::Temporal);
                            } else if i.key_pressed(Key::Num5) {
                                direct_page = Some(BenchPage::Io);
                            } else if i.key_pressed(Key::Num6) {
                                direct_page = Some(BenchPage::BvhRt);
                            } else if i.key_pressed(Key::Num7) {
                                direct_page = Some(BenchPage::DxilSm6);
                            } else if i.key_pressed(Key::Num8) {
                                direct_page = Some(BenchPage::Fsr4Fg);
                            } else if i.key_pressed(Key::Num9) {
                                direct_page = Some(BenchPage::XboxGdk);
                            } else if i.key_pressed(Key::Num0) {
                                direct_page = Some(BenchPage::DxilSm66);
                            }
                        }
                        kb_state = keyboard_to_gamepad_state_suppressed(
                            i,
                            &env.game_window_cfg.input_mapping,
                            win.game_window.suppressed_hotkey_keys,
                        );
                    }
                });
            } else {
                // Always release mouse capture on focus loss.
                win.game_window.mouse_captured = false;
            }

            // Forward merged physical XInput + keyboard gamepad input when overlay is closed,
            // or an opt-in diagnostic BTN_A pulse even when the window lacks OS focus.
            let accept_live_input = single_window || vp_focused;
            let diag_auto_a =
                !win.game_window.overlay.open && win.game_window.diag_auto_press_a.is_active();
            if let Some(merged_slot0) = resolve_slot0_gamepad_input(
                single_window,
                vp_focused,
                win.game_window.overlay.open,
                diag_auto_a,
                env.hw_slots[0],
                kb_state,
            ) {
                let newly_pressed = merged_slot0.buttons & !win.prev_gamepad_buttons;
                win.prev_gamepad_buttons = merged_slot0.buttons;

                if accept_live_input
                    && let Some(bench_cfg) = &win.session.bench_settings
                {
                    let mut cfg = bench_cfg.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(p) = direct_page {
                        cfg.active_page = p;
                    } else if newly_pressed & BTN_LEFT_SHOULDER != 0 {
                        cfg.active_page = cfg.active_page.prev();
                    } else if newly_pressed & BTN_RIGHT_SHOULDER != 0 {
                        cfg.active_page = cfg.active_page.next();
                    }
                }

                if let Some(input) = win.session.input() {
                    let _ = input.set_gamepad_state(0, merged_slot0);
                    for (slot_idx, gp) in env.hw_slots.iter().enumerate().skip(1) {
                        let slot_state = if accept_live_input {
                            *gp
                        } else {
                            GamepadState::default()
                        };
                        let _ = input.set_gamepad_state(slot_idx as u8, slot_state);
                    }
                }
            } else {
                win.prev_gamepad_buttons = env.hw_slots[0].buttons;
                if let Some(input) = win.session.input() {
                    for slot_idx in 0..MAX_GAMEPAD_SLOTS {
                        let _ = input.set_gamepad_state(slot_idx as u8, GamepadState::default());
                    }
                }
            }

            // Upload newest readback PresentedFrame into this window's TextureHandle, and track
            // frametime/FPS from `frame_count` so HUD metrics stay live during zero-readback
            // native Vulkan presentation as well as readback fallback.
            let frame_count = win.session.frame_sink.frame_count();
            if frame_count > 0 && win.last_frame_count != Some(frame_count) {
                let now = Instant::now();
                if let (Some(prev_time), Some(prev_count)) =
                    (win.last_frame_instant, win.last_frame_count)
                    && frame_count > prev_count
                {
                    let dt_secs = now.duration_since(prev_time).as_secs_f32();
                    let delta_frames = frame_count.saturating_sub(prev_count) as f32;
                    if dt_secs > 0.0001 {
                        let frame_ms = (dt_secs * 1000.0) / delta_frames;
                        win.game_window.frame_history.push_frame_ms(frame_ms);
                        let inst_fps = delta_frames / dt_secs;
                        win.fps_ema = if win.fps_ema == 0.0 {
                            inst_fps
                        } else {
                            win.fps_ema * 0.85 + inst_fps * 0.15
                        };
                    }
                }
                win.last_frame_instant = Some(now);
                win.last_frame_count = Some(frame_count);
            }
            let runtime_state = win
                .session
                .state
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .clone();
            let first_nonblack_seen = win.session.frame_sink.has_first_nonblack_frame();
            let tracker_now = Instant::now();
            // Poll in-flight compiles before completed counters so Release->Acquire ordering
            // prevents a 1-frame gap when a compile increments completed and drops its guard.
            let in_flight_compiles = win.session.in_flight_shader_compiles();
            let startup_compiling_pipelines = win.startup_pipeline_tracker.update(
                frame_count,
                win.session.pipeline_creations_count(),
                win.session.pso_created_count(),
                in_flight_compiles,
                tracker_now,
            );
            let startup_screen_visible = should_show_startup_screen(
                &runtime_state,
                first_nonblack_seen,
                win.session.captures_first_nonblack(),
                frame_count,
                startup_compiling_pipelines,
            );
            if matches!(runtime_state, RuntimeState::Running { .. }) && !startup_screen_visible {
                win.session.record_startup_barrier_end();
            }
            // In-game pill: only the pill honours the toggle; the startup screen never does.
            let raw_pill = win.startup_pipeline_tracker.compilation_pill(tracker_now);

            // Expire any stale corner toast before evaluating the native presentation gate.
            let now = Instant::now();
            if win
                .game_window
                .toast
                .as_ref()
                .is_some_and(|t| !t.is_active(now))
            {
                win.game_window.toast = None;
            }

            let runtime_is_starting = matches!(runtime_state, RuntimeState::Starting);
            let runtime_running_or_starting = matches!(
                runtime_state,
                RuntimeState::Starting | RuntimeState::Running { .. }
            );
            let make_gate = |win: &TitleWindowSession,
                             cfg: &GameWindowConfig,
                             pill_active: bool,
                             toast_active: bool| {
                evaluate_native_present_gate(&ReadbackGateInputs {
                    has_native_presenter: win.session.has_native_presenter(),
                    has_native_surface: win.native_surface.is_some(),
                    native_enabled_in_config: cfg.native_vulkan_present,
                    capture_first_nonblack: win.session.captures_first_nonblack(),
                    first_nonblack_seen,
                    frames_presented: frame_count,
                    startup_compiling_pipelines,
                    runtime_is_starting,
                    runtime_is_running_or_starting: runtime_running_or_starting,
                    overlay_open: win.game_window.overlay.open,
                    perf_hud_visible: cfg.perf_overlay != crate::perf_hud::PerfOverlayLevel::Off,
                    toast_active,
                    compilation_indicator_active: pill_active,
                    native_overlay_compositor_ready: win.session.overlay_compositor_ready(),
                    screenshot_pending: win.pending_screenshot.is_some(),
                    session_uses_cpu_upscaler: win.session.uses_cpu_upscaler(),
                    fallback_reason: win.session.native_present_fallback(),
                })
            };

            let compilation_pill_pre = raw_pill.filter(|_| {
                matches!(runtime_state, RuntimeState::Running { .. })
                    && compilation_pill_visible(
                        env.game_window_cfg.show_compilation_indicator,
                        startup_screen_visible,
                        raw_pill,
                    )
            });
            let toast_active_pre = win
                .game_window
                .toast
                .as_ref()
                .is_some_and(|t| t.is_active(now));
            let pre_gate = make_gate(
                win,
                env.game_window_cfg,
                compilation_pill_pre.is_some(),
                toast_active_pre,
            );
            let session_id = win.session_id;
            let screenshot_pending = win.pending_screenshot.is_some();
            poll_viewport_frame_upload(
                &win.session.frame_sink,
                &mut win.last_frame_index,
                pre_gate.show_native_surface,
                screenshot_pending,
                |frame| {
                    let img = ColorImage::from_rgba_unmultiplied(
                        [frame.width as usize, frame.height as usize],
                        &frame.rgba8,
                    );
                    match &mut win.texture {
                        Some(tex) => tex.set(img, TextureOptions_nearest()),
                        None => {
                            win.texture = Some(vp_ctx.load_texture(
                                format!("nyxia-title-viewport-{session_id}"),
                                img,
                                TextureOptions_nearest(),
                            ));
                        }
                    }
                },
            );
            // The window texture holds whatever was read back last. With the menu open and no
            // game picture coming, that is an old frame, which must not show behind the menu.
            if pre_gate.status == crate::native_surface::NativePresentStatus::MenuWithoutGameFrame
                && win.texture.take().is_some()
            {
                vp_ctx.request_repaint();
            }

            let res_stats = win.session.resource_stats();
            let cache_stats = win.session.shader_cache_stats();
            let val_errs = win.session.validation_errors.load(Ordering::Acquire);
            let logs_snapshot = win
                .session
                .logs
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .clone();

            // Pure chrome-free full-window black game surface
            let dark_overlay = palette.for_dark_overlay();
            egui::CentralPanel::default()
                .frame(egui::Frame::NONE.fill(Color32::BLACK).inner_margin(Margin::ZERO))
                .show(vp_ctx, |ui| match &runtime_state {
                    RuntimeState::Diagnostics(diag) => {
                        ui.add_space(16.0);
                        ui.horizontal(|ui| {
                            ui.add_space(16.0);
                            theme::card_frame(&dark_overlay).show(ui, |ui| {
                                ui.label(
                                    theme::text_section_title(
                                        "Unsupported / Unresolved Guest Imports",
                                    )
                                    .color(dark_overlay.badge_warn_fg),
                                );
                                ui.add_space(4.0);
                                ui.label(
                                    theme::text_caption(format!(
                                        "Executable: {} | Entry RVA: 0x{:08X} | ImageBase: 0x{:016X}",
                                        diag.executable_path,
                                        diag.entry_point_rva,
                                        diag.image_base
                                    ))
                                    .color(dark_overlay.text_secondary),
                                );
                                ui.label(
                                    theme::text_caption(format!(
                                        "Sections: {} | Imported DLLs: {} | Unresolved APIs: {}",
                                        diag.sections.len(),
                                        diag.imported_dlls.len(),
                                        diag.unresolved.len()
                                    ))
                                    .color(dark_overlay.text_secondary),
                                );
                                ui.add_space(6.0);
                                ScrollArea::vertical().show(ui, |ui| {
                                    for (dll, sym) in &diag.unresolved {
                                        ui.label(
                                            theme::text_mono_caption(format!("• {dll} ! {sym}"))
                                                .color(dark_overlay.text_primary),
                                        );
                                    }
                                });
                            });
                        });
                    }
                    RuntimeState::Failed(err) => {
                        ui.add_space(16.0);
                        ui.horizontal(|ui| {
                            ui.add_space(16.0);
                            theme::card_frame(&dark_overlay).show(ui, |ui| {
                                ui.label(
                                    theme::text_section_title("Guest Runtime Error")
                                        .color(dark_overlay.badge_warn_fg),
                                );
                                ui.add_space(4.0);
                                ui.label(
                                    theme::text_body(err).color(dark_overlay.text_secondary),
                                );
                            });
                        });
                    }
                    RuntimeState::Stopped if frame_count == 0 && win.texture.is_none() => {
                        ui.vertical_centered(|ui| {
                            let avail_h = ui.available_height();
                            ui.add_space((avail_h * 0.5 - 56.0).max(16.0));
                            theme::card_frame(&dark_overlay).show(ui, |ui| {
                                ui.set_min_width(300.0);
                                ui.vertical_centered(|ui| {
                                    ui.label(
                                        theme::text_section_title(
                                            "Session stopped before first frame",
                                        )
                                        .color(dark_overlay.text_primary),
                                    );
                                    ui.add_space(6.0);
                                    ui.label(
                                        theme::text_caption(
                                            "Press Shift+Tab to restart or return to library.",
                                        )
                                        .color(dark_overlay.text_secondary),
                                    );
                                });
                            });
                        });
                    }
                    _ if startup_screen_visible => {
                        // Host pipelines only; prepared PSOs come from the tracker and are labelled
                        // separately (they advance while the host count is still 0).
                        let (gfx_psos, comp_psos) = res_stats.map_or((0, 0), |r| {
                            (r.graphics_pipelines.live, r.compute_pipelines.live)
                        });
                        let (hits, misses) = cache_stats.map_or((0, 0), |c| (c.hits, c.misses));
                        let progress = StartupPipelineProgress {
                            elapsed: win.session.session_started_at().elapsed(),
                            psos_prepared: win.startup_pipeline_tracker.psos_prepared(),
                            host_gfx_pipelines: gfx_psos,
                            host_compute_pipelines: comp_psos,
                            cache_hits: hits,
                            cache_misses: misses,
                            cache_load: win.session.shader_cache_load_outcome(),
                            checkpoint: win.session.shader_cache_checkpoint(),
                            psos_per_sec: win.startup_pipeline_tracker.psos_per_sec(tracker_now),
                            idle_for: win.startup_pipeline_tracker.idle_for(tracker_now),
                        };
                        render_startup_pipeline_screen(ui, palette, &progress);
                    }
                    _ => {
                        let avail = ui.max_rect();
                        if let Some(tex) = &win.texture {
                            let target_rect = compute_aspect_letterbox_rect(
                                avail,
                                tex.resolution_vec2(),
                                env.game_window_cfg.preserve_aspect_ratio,
                            );
                            let resp = ui.put(
                                target_rect,
                                Image::new((tex.id(), target_rect.size())).sense(egui::Sense::click()),
                            );
                            if resp.clicked()
                                && env.game_window_cfg.mouse_capture
                                && !win.game_window.overlay.open
                            {
                                win.game_window.mouse_captured = true;
                            }
                        }
                    }
                });

            let adapter_name = match &runtime_state {
                RuntimeState::Running { adapter_name } => adapter_name.as_str(),
                RuntimeState::Starting => "Starting...",
                RuntimeState::Diagnostics(_) => "PE32+ Diagnostics",
                RuntimeState::Failed(_) => "Failed",
                RuntimeState::Stopped => "Stopped",
            };
            let bench_active_page = win
                .session
                .bench_settings
                .as_ref()
                .map(|s| s.lock().unwrap_or_else(|e| e.into_inner()).active_page);
            let frame_stall = win
                .startup_pipeline_tracker
                .time_since_last_frame_advance(tracker_now);

            // Attach the Win32 child surface if needed and query its current physical extent so
            // the unified GPU overlay compositor tessellates in exact swapchain pixels.
            let mut client_extent_pre: Option<(u32, u32)> = None;
            if let Some(surface) = &mut win.native_surface {
                if !surface.is_parent_attached() && !close_requested {
                    let attach_title = format!("Nyxia — {}", win.session.title_name);
                    if surface.attach_to_viewport_by_title(&attach_title, &claimed_parents) {
                        if let Some(parent) = surface.parent_hwnd() {
                            claimed_parents.push(parent);
                        }
                        win.last_surface_extent = None;
                        win.last_surface_visible = None;
                    }
                }
                let (cw, ch) = surface.parent_client_size();
                if cw > 0 && ch > 0 {
                    client_extent_pre = Some((cw, ch));
                }
            }
            let native_overlay_extent =
                client_extent_pre.or_else(|| win.session.native_swapchain_extent());

            // Build F3 HUD snapshot once with the current presentation status label.
            let build_perf_snap = |win: &mut TitleWindowSession,
                                   perf_level: crate::perf_hud::PerfOverlayLevel,
                                   status: crate::native_surface::NativePresentStatus| {
                (perf_level != crate::perf_hud::PerfOverlayLevel::Off).then(|| {
                    let detailed_or_dev = matches!(
                        perf_level,
                        crate::perf_hud::PerfOverlayLevel::Detailed
                            | crate::perf_hud::PerfOverlayLevel::Developer
                    );
                    if detailed_or_dev {
                        win.game_window.vram_cache.refresh_if_due(
                            tracker_now,
                            || win.session.memory_budget_usage(),
                            || win.session.device_memory_budget(),
                        );
                    }
                    let milestones = snapshot_gpu_execution_milestones()
                        .saturating_sub(win.game_window.baseline_milestones);
                    let fssm =
                        fssm_counters_delta(fssm_emit_counters(), win.game_window.baseline_fssm);
                    PerfHudSnapshot {
                        fps: if win.game_window.frame_history.is_empty() {
                            win.fps_ema
                        } else {
                            win.game_window.frame_history.fps()
                        },
                        frame_time_ms: win.game_window.frame_history.latest_ms(),
                        one_percent_low_fps: win.game_window.frame_history.one_percent_low_fps(),
                        cpu_frame_ms: (!win.game_window.frame_history.is_empty())
                            .then_some(win.game_window.frame_history.mean_ms()),
                        gpu_frame_ms: detailed_or_dev
                            .then(|| win.session.gpu_frame_ms())
                            .flatten(),
                        gpu_util_pct: None,
                        dedicated_vram: win.game_window.vram_cache.live_budget_usage(),
                        device_memory_budget: win.game_window.vram_cache.device_memory_budget(),
                        system_mem: if detailed_or_dev {
                            query_memory_snapshot()
                        } else {
                            Default::default()
                        },
                        milestones,
                        resources: res_stats,
                        shader_cache: cache_stats,
                        fssm_fallbacks: fssm,
                        validation_errors: val_errs,
                        guest_faults: if perf_level == crate::perf_hud::PerfOverlayLevel::Developer
                        {
                            win.session.guest_faults()
                        } else {
                            None
                        },
                        present_mode_label: status.label(),
                        nyxia_sha: version::GIT_SHA,
                        gantry_sha: version::GANTRY_GIT_SHA,
                    }
                })
            };

            let mut native_overlay_step = None;
            let use_native_overlay = pre_gate.show_native_surface
                && native_overlay_extent.is_some()
                && win.session.overlay_compositor_ready();
            let overlay_open_before = win.game_window.overlay.open;
            let perf_level_before = env.game_window_cfg.perf_overlay;
            let toast_count_before = win.game_window.toast.as_ref().map(|t| t.expires_at);

            if use_native_overlay {
                let (surf_w, surf_h) = native_overlay_extent.expect("checked Some above");
                win.native_present_status = pre_gate.status;
                let perf_snap =
                    build_perf_snap(win, env.game_window_cfg.perf_overlay, pre_gate.status);
                let overlay_params = OverlayParams {
                    session_id: win.session_id,
                    title_name: &win.session.title_name,
                    adapter_name,
                    fullscreen: win.game_window.fullscreen,
                    always_on_top: win.game_window.always_on_top,
                    preserve_aspect_ratio: env.game_window_cfg.preserve_aspect_ratio,
                    native_vulkan_present_enabled: env.game_window_cfg.native_vulkan_present,
                    show_compilation_indicator: env.game_window_cfg.show_compilation_indicator,
                    native_present_status: pre_gate.status,
                    mouse_capture_enabled: env.game_window_cfg.mouse_capture,
                    mouse_captured: win.game_window.mouse_captured,
                    mouse_release_shortcut: env.game_window_cfg.mouse_release_shortcut,
                    frame_cap_mode: *env.frame_cap_mode,
                    upscaler_backend: *env.upscaler_backend,
                    upscaler_quality: *env.upscaler_quality,
                    upscaler_sharpness: *env.upscaler_sharpness,
                    perf_level: env.game_window_cfg.perf_overlay,
                    audio_volume: if win.session.has_audio() {
                        win.session.audio_volume()
                    } else {
                        env.game_window_cfg.audio_volume
                    },
                    audio_muted: if win.session.has_audio() {
                        win.session.is_audio_muted()
                    } else {
                        env.game_window_cfg.audio_muted
                    },
                    has_audio: win.session.has_audio(),
                    can_pause: win.session.can_pause(),
                    is_paused: win.session.is_paused(),
                    hw_slots: env.hw_slots,
                    input_mapping: &env.game_window_cfg.input_mapping,
                    bench_active_page,
                    bench_report_running: win.bench_report_running,
                    bench_report_status: win.bench_report_status.as_ref(),
                    bench_report: win.bench_report.as_ref(),
                    open_issue_status: win.open_issue_status.as_ref(),
                    show_runtime_logs: win.show_runtime_logs,
                    logs_snapshot: &logs_snapshot,
                };
                let toast_ref = win.game_window.toast.as_ref();
                let mut step = win.unified_overlay.update(
                    vp_ctx,
                    UnifiedOverlayInputs {
                        now: tracker_now,
                        session_id: win.session_id,
                        surface_w: surf_w,
                        surface_h: surf_h,
                        palette,
                        overlay_state: &mut win.game_window.overlay,
                        overlay_params: &overlay_params,
                        perf_level: env.game_window_cfg.perf_overlay,
                        frame_history: &win.game_window.frame_history,
                        perf_snap: perf_snap.as_ref(),
                        compilation_pill: compilation_pill_pre.as_ref(),
                        frame_stall,
                        toast: toast_ref,
                    },
                );
                let act = std::mem::take(&mut step.action);
                apply_overlay_actions(
                    win,
                    act,
                    &mut env,
                    &mut outcome,
                    &mut take_screenshot_now,
                    &mut restart_title,
                    &mut return_to_library,
                );
                native_overlay_step = Some(step);
            } else {
                let overlay_params = OverlayParams {
                    session_id: win.session_id,
                    title_name: &win.session.title_name,
                    adapter_name,
                    fullscreen: win.game_window.fullscreen,
                    always_on_top: win.game_window.always_on_top,
                    preserve_aspect_ratio: env.game_window_cfg.preserve_aspect_ratio,
                    native_vulkan_present_enabled: env.game_window_cfg.native_vulkan_present,
                    show_compilation_indicator: env.game_window_cfg.show_compilation_indicator,
                    native_present_status: win.native_present_status,
                    mouse_capture_enabled: env.game_window_cfg.mouse_capture,
                    mouse_captured: win.game_window.mouse_captured,
                    mouse_release_shortcut: env.game_window_cfg.mouse_release_shortcut,
                    frame_cap_mode: *env.frame_cap_mode,
                    upscaler_backend: *env.upscaler_backend,
                    upscaler_quality: *env.upscaler_quality,
                    upscaler_sharpness: *env.upscaler_sharpness,
                    perf_level: env.game_window_cfg.perf_overlay,
                    audio_volume: if win.session.has_audio() {
                        win.session.audio_volume()
                    } else {
                        env.game_window_cfg.audio_volume
                    },
                    audio_muted: if win.session.has_audio() {
                        win.session.is_audio_muted()
                    } else {
                        env.game_window_cfg.audio_muted
                    },
                    has_audio: win.session.has_audio(),
                    can_pause: win.session.can_pause(),
                    is_paused: win.session.is_paused(),
                    hw_slots: env.hw_slots,
                    input_mapping: &env.game_window_cfg.input_mapping,
                    bench_active_page,
                    bench_report_running: win.bench_report_running,
                    bench_report_status: win.bench_report_status.as_ref(),
                    bench_report: win.bench_report.as_ref(),
                    open_issue_status: win.open_issue_status.as_ref(),
                    show_runtime_logs: win.show_runtime_logs,
                    logs_snapshot: &logs_snapshot,
                };
                let act = render_in_game_overlay(
                    vp_ctx,
                    palette,
                    &mut win.game_window.overlay,
                    &overlay_params,
                );
                apply_overlay_actions(
                    win,
                    act,
                    &mut env,
                    &mut outcome,
                    &mut take_screenshot_now,
                    &mut restart_title,
                    &mut return_to_library,
                );
            }

            // Handle F12 / overlay screenshot action (one-shot readback when in zero-readback
            // native mode; always captures the clean guest frame prior to overlay compositing).
            let latest_index = if take_screenshot_now || win.pending_screenshot.is_some() {
                win.session.frame_sink.latest_frame_index()
            } else {
                None
            };
            let mut save_requested = false;
            if take_screenshot_now {
                if win.readback_guard.is_none() {
                    // Continuous readback is currently off: arm temporary readback until a fresh frame arrives.
                    win.pending_screenshot = Some(PendingScreenshot {
                        baseline_frame_index: latest_index,
                        started_at: now,
                    });
                } else if latest_index.is_some() {
                    save_requested = true;
                } else {
                    win.game_window.toast = Some(ToastNotification::new(
                        "No frame available yet to capture",
                        true,
                        now,
                    ));
                }
            } else if let Some(pending) = win.pending_screenshot {
                if pending.is_ready(latest_index) {
                    win.pending_screenshot = None;
                    save_requested = true;
                } else if pending.is_timed_out(now) {
                    win.pending_screenshot = None;
                    win.game_window.toast = Some(ToastNotification::new(
                        "Timed out waiting for a fresh frame to capture",
                        true,
                        now,
                    ));
                }
            }
            let save_frame_now = save_requested
                .then(|| win.session.frame_sink.latest_frame())
                .flatten();
            if let Some(frame) = &save_frame_now {
                let dir = resolve_screenshots_dir(env.game_window_cfg.screenshots_dir.as_deref());
                let toast = match save_frame_screenshot_atomic(
                    &dir,
                    frame,
                    &mut win.game_window.screenshot_seq,
                ) {
                    Ok(saved) => {
                        let name = saved
                            .file_name()
                            .and_then(|s| s.to_str())
                            .unwrap_or("screenshot.png");
                        ToastNotification::new(format!("Saved screenshot: {name}"), false, now)
                    }
                    Err(err) => ToastNotification::new(
                        format!("Screenshot failed: {err}"),
                        true,
                        now,
                    ),
                };
                win.game_window.toast = Some(toast);
            }

            // Re-evaluate compilation pill & native presentation gate after overlay actions and
            // screenshot handling so any setting toggle or toast update takes effect immediately.
            let compilation_pill = raw_pill.filter(|_| {
                matches!(runtime_state, RuntimeState::Running { .. })
                    && compilation_pill_visible(
                        env.game_window_cfg.show_compilation_indicator,
                        startup_screen_visible,
                        raw_pill,
                    )
            });
            let perf_level = env.game_window_cfg.perf_overlay;
            let toast_active = win.game_window.toast.as_ref().is_some_and(|t| t.is_active(now));
            let gate = make_gate(
                win,
                env.game_window_cfg,
                compilation_pill.is_some(),
                toast_active,
            );
            win.native_present_status = gate.status;
            if gate.hold_readback_guard {
                let sink = &win.session.frame_sink;
                win.readback_guard
                    .get_or_insert_with(|| sink.acquire_continuous_readback())
                    .set_reason(gate.status.readback_reason());
            } else {
                win.readback_guard = None;
            }

            // Keep Windows child presentation HWND synchronized in physical pixels.
            if let Some(surface) = &mut win.native_surface {
                let (client_w, client_h) = surface.parent_client_size();
                let sync_plan = compute_surface_sync_plan(
                    client_w,
                    client_h,
                    gate.show_native_surface,
                    win.last_surface_extent,
                    win.last_surface_visible,
                );
                if sync_plan.should_resize_presenter {
                    win.session
                        .request_native_resize(sync_plan.resize_extent.0, sync_plan.resize_extent.1);
                }
                surface.apply_sync(sync_plan);
                win.last_surface_extent = Some(sync_plan.resize_extent);
                win.last_surface_visible = Some(sync_plan.show_window);
            }

            let closing = close_requested || return_to_library || restart_title;
            let ui_state_mutated = overlay_open_before != win.game_window.overlay.open
                || perf_level_before != perf_level
                || toast_count_before != win.game_window.toast.as_ref().map(|t| t.expires_at);

            if gate.show_native_surface {
                let mut overlay_changed = false;
                if let Some(step) = native_overlay_step {
                    overlay_changed = step.changed;
                    let atlas_delivered = if !step.atlas_updates.is_empty() {
                        win.session.enqueue_overlay_atlas_updates(step.atlas_updates)
                    } else {
                        true
                    };
                    if !atlas_delivered {
                        // Presenter detached concurrently between pre-gate and delivery; reset the
                        // dedicated egui context so re-entry re-emits fresh SetFull atlas uploads.
                        let _ = win.unified_overlay.reset_for_gate_flip(Some(vp_ctx));
                        vp_ctx.request_repaint();
                    } else {
                        if let Some(frame_opt) = step.frame_update {
                            win.session.set_overlay_mesh_frame(frame_opt);
                        }
                        if step.needs_repaint || ui_state_mutated {
                            vp_ctx.request_repaint();
                        }
                    }
                } else if win.session.overlay_compositor_ready() {
                    // Transitioned from readback -> native surface on this frame; repaint
                    // immediately so the unified GPU overlay populates on the next tick.
                    vp_ctx.request_repaint();
                } else if let Some(clear_frame) =
                    win.unified_overlay.clear_if_active(Some(vp_ctx))
                {
                    // The compositor stopped working: drop what was staged for it. A later
                    // compositor starts from fresh atlases.
                    win.session.set_overlay_mesh_frame(clear_frame);
                    let _ = win.unified_overlay.reset_for_gate_flip(Some(vp_ctx));
                }
                if should_represent_native_overlay(
                    gate.show_native_surface,
                    win.game_window.overlay.open,
                    compilation_pill.is_some(),
                    toast_active,
                    overlay_changed,
                    closing,
                    frame_stall,
                    win.game_window.last_native_represent_at,
                    tracker_now,
                ) {
                    win.game_window.last_native_represent_at = Some(tracker_now);
                    let _ = win.session.represent_native_overlay();
                }
                if compilation_pill.is_some() {
                    vp_ctx.request_repaint_after(Duration::from_millis(66));
                }
            } else {
                win.game_window.last_native_represent_at = None;
                // Readback / startup / fallback path: clear any staged GPU overlay mesh and render
                // the single-source egui widgets on `vp_ctx`.
                if native_overlay_step.is_some() {
                    // Same-frame gate flip (e.g. toggling display mode / native Vulkan off from
                    // Shift+Tab) happened after the dedicated egui context already consumed its
                    // `textures_delta`. Reset the host and free old atlas IDs so switching back to
                    // native presentation re-uploads fresh atlases instead of skipping draws.
                    let frees = win.unified_overlay.reset_for_gate_flip(Some(vp_ctx));
                    win.session.set_overlay_mesh_frame(None);
                    if !frees.is_empty() {
                        let _ = win.session.enqueue_overlay_atlas_updates(frees);
                    }
                } else {
                    if let Some(clear_frame) = win.unified_overlay.clear_if_active(Some(vp_ctx)) {
                        win.session.set_overlay_mesh_frame(clear_frame);
                    }
                    let frees = win.unified_overlay.take_pending_frees();
                    if !frees.is_empty() {
                        let _ = win.session.enqueue_overlay_atlas_updates(frees);
                    }
                }
                if use_native_overlay {
                    // Native surface was toggled off mid-frame (e.g. from Shift+Tab); repaint
                    // immediately so eframe paints the fallback cleanly without a 1-frame gap.
                    vp_ctx.request_repaint();
                }
                if let Some(toast) = &win.game_window.toast {
                    if toast.is_active(now) {
                        render_toast(vp_ctx, win.session_id, palette, toast, now);
                    } else {
                        win.game_window.toast = None;
                    }
                }
                if let Some(snap) = build_perf_snap(win, perf_level, gate.status) {
                    render_perf_hud(
                        vp_ctx,
                        win.session_id,
                        perf_level,
                        palette,
                        &win.game_window.frame_history,
                        &snap,
                    );
                }
                if let Some(pill) = compilation_pill {
                    render_compilation_pill(vp_ctx, win.session_id, palette, &pill, frame_stall);
                    vp_ctx.request_repaint_after(Duration::from_millis(66));
                }
            }

            // Send ViewportCommand transitions only when state changes (not every frame)
            if win.game_window.applied_fullscreen != Some(win.game_window.fullscreen) {
                vp_ctx.send_viewport_cmd(ViewportCommand::Fullscreen(win.game_window.fullscreen));
                win.game_window.applied_fullscreen = Some(win.game_window.fullscreen);
            }
            if win.game_window.applied_always_on_top != Some(win.game_window.always_on_top) {
                let lvl = if win.game_window.always_on_top {
                    WindowLevel::AlwaysOnTop
                } else {
                    WindowLevel::Normal
                };
                vp_ctx.send_viewport_cmd(ViewportCommand::WindowLevel(lvl));
                win.game_window.applied_always_on_top = Some(win.game_window.always_on_top);
            }
            if win.game_window.applied_mouse_capture != Some(win.game_window.mouse_captured) {
                if win.game_window.mouse_captured {
                    // Send Confined first so X11 (where Locked is unsupported) retains confinement
                    // while macOS/Windows/Wayland upgrade to Locked.
                    vp_ctx.send_viewport_cmd(ViewportCommand::CursorGrab(CursorGrab::Confined));
                    vp_ctx.send_viewport_cmd(ViewportCommand::CursorGrab(CursorGrab::Locked));
                } else {
                    vp_ctx.send_viewport_cmd(ViewportCommand::CursorGrab(CursorGrab::None));
                }
                vp_ctx.send_viewport_cmd(ViewportCommand::CursorVisible(
                    !win.game_window.mouse_captured,
                ));
                win.game_window.applied_mouse_capture = Some(win.game_window.mouse_captured);
            }
        });

        if close_requested || return_to_library || restart_title {
            // Release cursor grab before tearing down viewport
            if win.game_window.mouse_captured {
                ctx.send_viewport_cmd_to(
                    win.viewport_id,
                    ViewportCommand::CursorGrab(CursorGrab::None),
                );
                ctx.send_viewport_cmd_to(win.viewport_id, ViewportCommand::CursorVisible(true));
            }
            if let Some([x, y, w, h]) = win.game_window.last_window_rect {
                env.game_window_cfg.pos_x = Some(x);
                env.game_window_cfg.pos_y = Some(y);
                env.game_window_cfg.width = w;
                env.game_window_cfg.height = h;
                outcome.config_dirty = true;
            }
            if restart_title {
                outcome.restart_targets.push(win.launch_target.clone());
            }
            if let Some(surface) = &mut win.native_surface {
                if let Some(parent) = surface.parent_hwnd() {
                    claimed_parents.retain(|&p| p != parent);
                }
                surface.detach_to_hidden_popup();
            }
            win.readback_guard = None;
            win.session.note_stop_reason(stop_reason(
                capture_exit,
                timed_out,
                restart_title,
                return_to_library,
            ));
            let ends_process = closes_the_process(
                win.launch_cli.is_some(),
                timed_out,
                capture_exit,
                return_to_library,
                restart_title,
            );
            if ends_process {
                // Before the stop, so that the guest sees a quiet exit and no failure.
                win.session.frame_sink.request_exit();
                outcome.exit_app = true;
            }
            if win.launch_cli.is_some() {
                finalize_cli_launch_on_close(win, timed_out);
            } else {
                win.session.stop();
            }
            if let Some(surface) = win.native_surface.take() {
                outcome.pending_destroys.push(PendingSurfaceDestroy::new(
                    surface,
                    win.session.native_teardown_done(),
                ));
            }
            outcome.to_remove.push(idx);
        }
    }

    outcome
}

#[allow(clippy::too_many_arguments)]
fn apply_overlay_actions(
    win: &mut TitleWindowSession,
    act: overlay::OverlayAction,
    env: &mut LaunchViewportEnv<'_>,
    outcome: &mut LaunchViewportOutcome,
    take_screenshot_now: &mut bool,
    restart_title: &mut bool,
    return_to_library: &mut bool,
) {
    if act.resume {
        win.game_window.overlay.close();
    }
    if act.toggle_pause {
        let cur = win.session.is_paused();
        let _ = win.session.set_paused(!cur);
    }
    if act.toggle_fullscreen {
        win.game_window.fullscreen = !win.game_window.fullscreen;
        env.game_window_cfg.borderless_fullscreen = win.game_window.fullscreen;
        outcome.config_dirty = true;
    }
    if act.toggle_always_on_top {
        win.game_window.always_on_top = !win.game_window.always_on_top;
        env.game_window_cfg.always_on_top = win.game_window.always_on_top;
        outcome.config_dirty = true;
    }
    if act.toggle_preserve_aspect {
        env.game_window_cfg.preserve_aspect_ratio = !env.game_window_cfg.preserve_aspect_ratio;
        outcome.config_dirty = true;
    }
    if act.toggle_native_vulkan_present {
        env.game_window_cfg.native_vulkan_present = !env.game_window_cfg.native_vulkan_present;
        outcome.config_dirty = true;
    }
    if act.toggle_compilation_indicator {
        env.game_window_cfg.show_compilation_indicator =
            !env.game_window_cfg.show_compilation_indicator;
        outcome.config_dirty = true;
    }
    if act.toggle_mouse_capture {
        env.game_window_cfg.mouse_capture = !env.game_window_cfg.mouse_capture;
        if !env.game_window_cfg.mouse_capture {
            win.game_window.mouse_captured = false;
        }
        outcome.config_dirty = true;
    }
    if let Some(sc) = act.new_mouse_release_shortcut {
        env.game_window_cfg.mouse_release_shortcut = sc;
        let _ = env.game_window_cfg.input_mapping.normalize(sc);
        outcome.config_dirty = true;
    }
    if let Some(cap) = act.new_frame_cap {
        *env.frame_cap_mode = cap;
        win.session.set_frame_cap(cap);
        outcome.config_dirty = true;
    }
    if let Some(backend) = act.new_upscaler_backend {
        *env.upscaler_backend = backend;
        sync_upscaler_settings(
            &win.session,
            backend,
            *env.upscaler_quality,
            *env.upscaler_sharpness,
        );
        outcome.config_dirty = true;
    }
    if let Some(quality) = act.new_upscaler_quality {
        *env.upscaler_quality = quality;
        sync_upscaler_settings(
            &win.session,
            *env.upscaler_backend,
            quality,
            *env.upscaler_sharpness,
        );
        outcome.config_dirty = true;
    }
    if let Some(sharp) = act.new_upscaler_sharpness {
        *env.upscaler_sharpness = sharp;
        sync_upscaler_settings(
            &win.session,
            *env.upscaler_backend,
            *env.upscaler_quality,
            sharp,
        );
        outcome.config_dirty = true;
    }
    if let Some(level) = act.new_perf_level {
        env.game_window_cfg.perf_overlay = level;
        outcome.config_dirty = true;
    }
    if let Some(vol) = act.new_audio_volume {
        env.game_window_cfg.audio_volume = vol.clamp(0.0, 1.0);
        win.session
            .set_audio_volume(env.game_window_cfg.audio_volume);
        outcome.config_dirty = true;
    }
    if let Some(muted) = act.new_audio_muted {
        env.game_window_cfg.audio_muted = muted;
        win.session.set_audio_muted(muted);
        outcome.config_dirty = true;
    }
    if let Some(page) = act.select_bench_page
        && let Some(bench_cfg) = &win.session.bench_settings
    {
        bench_cfg
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .active_page = page;
    }
    if act.run_bench_report && !win.bench_report_running {
        if let Some(bench_cfg) = &win.session.bench_settings {
            win.bench_report_running = true;
            win.bench_report_status = None;
            let _ = win.session.set_paused(true);
            let (tx, rx) = std::sync::mpsc::channel();
            win.bench_report_rx = Some(rx);
            let dev = Some(env.selected_device);
            let backend = *env.upscaler_backend;
            let quality = *env.upscaler_quality;
            let workload = bench_cfg
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .workload_level;
            std::thread::spawn(move || {
                let res = crate::bench::run_bench_suite(
                    &BenchPage::ALL,
                    100,
                    None,
                    dev,
                    true,
                    None,
                    backend,
                    quality,
                    workload,
                )
                .map_err(|e| format!("{e:#}"));
                let _ = tx.send(res);
            });
        }
    }
    if act.open_hardware_issue {
        let url = "https://github.com/jdominick05/nyxia/issues/new?template=hardware_report.yml";
        win.open_issue_status = Some(
            open_external_https_url(url)
                .map(|()| "Opened hardware issue form in browser.".to_string()),
        );
    }
    if act.toggle_logs {
        win.show_runtime_logs = !win.show_runtime_logs;
    }
    if act.take_screenshot {
        *take_screenshot_now = true;
    }
    if act.restart_title {
        *restart_title = true;
    }
    if act.return_to_library {
        *return_to_library = true;
    }
}

fn sync_upscaler_settings(
    session: &LaunchSession,
    backend: UpscalerBackend,
    quality: UpscalerQuality,
    sharpness: f32,
) {
    if let Some(d3d_cfg) = &session.demo3d_settings {
        let mut cfg = d3d_cfg.lock().unwrap_or_else(|e| e.into_inner());
        cfg.backend = backend;
        cfg.quality = quality;
        cfg.sharpness = sharpness;
    }
    if let Some(bench_cfg) = &session.bench_settings {
        let mut cfg = bench_cfg.lock().unwrap_or_else(|e| e.into_inner());
        cfg.backend = backend;
        cfg.quality = quality;
        cfg.sharpness = sharpness;
    }
}

#[allow(non_snake_case)]
fn TextureOptions_nearest() -> egui::TextureOptions {
    egui::TextureOptions::NEAREST
}
