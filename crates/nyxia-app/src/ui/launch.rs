use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use egui::{Align2, CornerRadius, Margin, Stroke, Vec2};
use nyxia_os::{GamepadState, MAX_GAMEPAD_SLOTS};

use super::{
    NyxiaApp, PackerMode, PendingRestartTarget, PendingSessionTeardown, Tab, TitleWindowSession,
};
use crate::bench::{BenchPage, BenchSessionSettings};
use crate::demo3d::Demo3dSettings;
use crate::game_window::{CliLaunchState, LaunchRequest, LaunchTarget, LaunchViewportEnv};
use crate::library::{self, EntryKind, LibraryEntry, VerifyStatus};
use crate::native_surface::NativePresentationSurface;
use crate::runtime::LaunchSession;
use crate::theme::{self, ThemePalette};

impl NyxiaApp {
    pub(super) fn handle_drag_and_drop(&mut self, ctx: &egui::Context) {
        let dropped = ctx.input(|i| i.raw.dropped_files.clone());
        if dropped.is_empty() {
            return;
        }
        let mut library_changed = false;
        for file in dropped {
            let path = file.path().to_path_buf();
            if self.active_tab == Tab::Packer {
                if path.is_dir() {
                    match self.packer_mode {
                        PackerMode::Pack => self.pack_input_dir = path.display().to_string(),
                        PackerMode::Delta => self.delta_updated_dir = path.display().to_string(),
                        PackerMode::Verify => {}
                    }
                } else if library::is_szvd_file(&path) {
                    match self.packer_mode {
                        PackerMode::Verify => self.verify_target_szvd = path.display().to_string(),
                        PackerMode::Delta => self.delta_base_szvd = path.display().to_string(),
                        PackerMode::Pack => {}
                    }
                }
            } else if path.is_dir() {
                if !self.config.library_dirs.contains(&path) {
                    self.config.library_dirs.push(path);
                    library_changed = true;
                }
            } else if library::is_szvd_file(&path) && !self.config.library_files.contains(&path) {
                self.config.library_files.push(path);
                library_changed = true;
            }
        }
        if library_changed {
            self.persist_config();
            self.rescan_library();
        }
    }

    pub(super) fn render_drop_overlay(&self, ctx: &egui::Context, palette: &ThemePalette) {
        let hovering = ctx.input(|i| !i.raw.hovered_files.is_empty());
        if !hovering {
            return;
        }
        let message = if self.active_tab == Tab::Packer {
            "Drop a folder or .szvd archive to populate the Packer input"
        } else {
            "Drop .szvd archives or title folders to add them to the Nyxia library"
        };
        egui::Area::new(egui::Id::unique("nyxia_drop_overlay"))
            .anchor(Align2::CENTER_TOP, Vec2::new(0.0, 18.0))
            .order(egui::Order::Foreground)
            .show(ctx, |ui| {
                egui::Frame::NONE
                    .fill(palette.accent_soft_bg)
                    .stroke(Stroke::new(2.0, palette.accent_bright))
                    .corner_radius(CornerRadius::same(10))
                    .inner_margin(Margin::symmetric(20, 12))
                    .show(ui, |ui| {
                        ui.label(
                            theme::text_body(message)
                                .strong()
                                .color(palette.accent_soft),
                        );
                    });
            });
    }

    fn alloc_session_id(&mut self) -> u64 {
        let id = self.next_session_id;
        self.next_session_id = self.next_session_id.saturating_add(1);
        id
    }

    pub(super) fn start_homebrew_demo(&mut self) {
        let title = "Nyxia D3D12 Homebrew Demo";
        if self
            .title_windows
            .iter()
            .any(|w| w.session.title_name == title)
        {
            return;
        }
        let id = self.alloc_session_id();
        let native_surface = if self.deterministic {
            None
        } else {
            NativePresentationSurface::create(
                self.config.game_window.width.max(1.0) as u32,
                self.config.game_window.height.max(1.0) as u32,
            )
        };
        let native_target = native_surface
            .as_ref()
            .map(NativePresentationSurface::target);
        let session = LaunchSession::start_homebrew_demo(
            Some(self.config.selected_device),
            true,
            self.config.frame_cap_mode,
            self.pipeline_cache_path.clone(),
            self.shader_cache_path.clone(),
            self.config.shader_cache_enabled,
            native_target,
        );
        self.title_windows.push(TitleWindowSession::new(
            id,
            LaunchTarget::HomebrewDemo,
            session,
            native_surface,
            &self.config.game_window,
        ));
    }

    pub(super) fn start_homebrew_3d_demo(&mut self) {
        let title = "Nyxia 3D Temporal Demo";
        if self
            .title_windows
            .iter()
            .any(|w| w.session.title_name == title)
        {
            return;
        }
        let id = self.alloc_session_id();
        let settings = Arc::new(std::sync::Mutex::new(Demo3dSettings {
            backend: self.config.upscaler_backend,
            quality: self.config.upscaler_quality,
            sharpness: self.config.upscaler_sharpness,
            frame_cap: self.config.frame_cap_mode,
        }));
        let session = LaunchSession::start_homebrew_3d_demo(
            Some(self.config.selected_device),
            true,
            settings,
        );
        self.title_windows.push(TitleWindowSession::new(
            id,
            LaunchTarget::Homebrew3dDemo,
            session,
            None,
            &self.config.game_window,
        ));
    }

    pub(super) fn start_bench(&mut self) {
        if self
            .title_windows
            .iter()
            .any(|w| w.session.title_name == crate::bench::BENCH_DISPLAY_TITLE)
        {
            return;
        }
        let id = self.alloc_session_id();
        let settings = Arc::new(std::sync::Mutex::new(BenchSessionSettings {
            active_page: BenchPage::Compute,
            workload_level: 4,
            backend: self.config.upscaler_backend,
            quality: self.config.upscaler_quality,
            sharpness: self.config.upscaler_sharpness,
            frame_cap: self.config.frame_cap_mode,
        }));
        let session = LaunchSession::start_bench(
            Some(self.config.selected_device),
            self.config.vulkan_validation,
            settings,
        );
        self.title_windows.push(TitleWindowSession::new(
            id,
            LaunchTarget::Bench,
            session,
            None,
            &self.config.game_window,
        ));
    }

    pub(super) fn start_title_launch(&mut self, entry: LibraryEntry) {
        if crate::bench::is_bench_szvd_path(&entry.path)
            || entry.display_name == crate::bench::BENCH_DISPLAY_TITLE
        {
            self.start_bench();
            return;
        }
        if self
            .title_windows
            .iter()
            .any(|w| w.session.title_name == entry.display_name)
        {
            return;
        }
        let save_slot_paths = self.resolve_launch_save_slot_paths();
        let target_slot_id = save_slot_paths.as_ref().map(|s| s.slot_id.as_str());
        if let Some(pending) = self.pending_session_teardowns.iter().find(|t| {
            t.locked_save_slot_id.as_deref() == target_slot_id
                && !t.teardown_done.load(Ordering::Acquire)
        }) {
            let target = LaunchTarget::Title(entry);
            if !self
                .pending_restarts
                .iter()
                .any(|r| launch_targets_match(&r.target, &target))
            {
                self.pending_restarts.push(PendingRestartTarget {
                    target,
                    wait_for: Arc::clone(&pending.teardown_done),
                });
            }
            return;
        }
        let id = self.alloc_session_id();
        let native_surface = if self.deterministic {
            None
        } else {
            NativePresentationSurface::create(
                self.config.game_window.width.max(1.0) as u32,
                self.config.game_window.height.max(1.0) as u32,
            )
        };
        let native_target = native_surface
            .as_ref()
            .map(NativePresentationSurface::target);
        let session = LaunchSession::start_title(
            entry.display_name.clone(),
            entry.path.clone(),
            None,
            Some(self.config.selected_device),
            self.config.vulkan_validation,
            self.config.frame_cap_mode,
            self.pipeline_cache_path.clone(),
            self.shader_cache_path.clone(),
            self.config.shader_cache_enabled,
            save_slot_paths,
            native_target,
            false,
            false,
            self.config.console_model.to_hle(),
        );
        self.title_windows.push(TitleWindowSession::new(
            id,
            LaunchTarget::Title(entry),
            session,
            native_surface,
            &self.config.game_window,
        ));
    }

    pub(super) fn start_launch_request(&mut self, req: LaunchRequest) {
        let entry = synthesize_launch_entry(&req.path);
        // Apply --fullscreen as a session-local override without mutating persisted config.
        let mut session_win_cfg = self.config.game_window.clone();
        if req.fullscreen {
            session_win_cfg.borderless_fullscreen = true;
        }
        let device = Some(req.device.unwrap_or(self.config.selected_device));
        let is_bench = crate::bench::is_bench_szvd_path(&entry.path)
            || entry.display_name == crate::bench::BENCH_DISPLAY_TITLE;
        if is_bench {
            if self
                .title_windows
                .iter()
                .any(|w| w.session.title_name == crate::bench::BENCH_DISPLAY_TITLE)
            {
                return;
            }
            let id = self.alloc_session_id();
            let settings = Arc::new(std::sync::Mutex::new(BenchSessionSettings {
                active_page: BenchPage::Compute,
                backend: self.config.upscaler_backend,
                quality: self.config.upscaler_quality,
                sharpness: self.config.upscaler_sharpness,
                frame_cap: self.config.frame_cap_mode,
                workload_level: 4,
            }));
            let session = LaunchSession::start_bench(device, req.validation, settings);
            let mut win =
                TitleWindowSession::new(id, LaunchTarget::Bench, session, None, &session_win_cfg);
            let mut cli_launch =
                CliLaunchState::from_request(&req, Arc::clone(&win.session.frame_sink));
            // The built-in bench runner does not execute a guest PE or wire HLE stderr tracing.
            cli_launch.trace_hle = false;
            win.launch_cli = Some(cli_launch);
            self.title_windows.push(win);
            return;
        }
        if self
            .title_windows
            .iter()
            .any(|w| w.session.title_name == entry.display_name)
        {
            return;
        }
        let id = self.alloc_session_id();
        let native_surface = if self.deterministic {
            None
        } else {
            NativePresentationSurface::create(
                session_win_cfg.width.max(1.0) as u32,
                session_win_cfg.height.max(1.0) as u32,
            )
        };
        let native_target = native_surface
            .as_ref()
            .map(NativePresentationSurface::target);
        let capture_first_nonblack = req.dump_first_nonblack_frame.is_some();
        let save_slot_paths = self.resolve_launch_save_slot_paths();
        let session = LaunchSession::start_title(
            entry.display_name.clone(),
            entry.path.clone(),
            req.entry.clone(),
            device,
            req.validation,
            self.config.frame_cap_mode,
            self.pipeline_cache_path.clone(),
            self.shader_cache_path.clone(),
            self.config.shader_cache_enabled,
            save_slot_paths,
            native_target,
            req.trace_hle,
            capture_first_nonblack,
            self.config.console_model.to_hle(),
        );
        let mut win = TitleWindowSession::new(
            id,
            LaunchTarget::Title(entry),
            session,
            native_surface,
            &session_win_cfg,
        );
        win.launch_cli = Some(CliLaunchState::from_request(
            &req,
            Arc::clone(&win.session.frame_sink),
        ));
        self.title_windows.push(win);
    }

    fn launch_restart_target(&mut self, target: LaunchTarget) {
        match target {
            LaunchTarget::HomebrewDemo => self.start_homebrew_demo(),
            LaunchTarget::Homebrew3dDemo => self.start_homebrew_3d_demo(),
            LaunchTarget::Bench => self.start_bench(),
            LaunchTarget::Title(entry) => self.start_title_launch(entry),
        }
    }

    pub(super) fn show_launch_viewport(&mut self, ctx: &egui::Context, palette: &ThemePalette) {
        self.pending_surface_destroys
            .retain_mut(|entry| !entry.poll_destroy());
        let (teardown_finished, ready_restarts) = self.poll_pending_session_teardowns();
        if teardown_finished && !self.deterministic {
            self.refresh_shader_cache_snapshot();
            self.refresh_save_overview();
        }
        for target in ready_restarts {
            self.launch_restart_target(target);
        }
        if self.title_windows.is_empty() {
            if (!self.pending_session_teardowns.is_empty() || !self.pending_restarts.is_empty())
                && !self.deterministic
            {
                ctx.request_repaint_after(Duration::from_millis(50));
            }
            return;
        }
        let hw_slots = if self.deterministic {
            [GamepadState::default(); MAX_GAMEPAD_SLOTS]
        } else {
            self.gamepad_poller.poll_slots()
        };
        let env = LaunchViewportEnv {
            palette,
            selected_device: self.config.selected_device,
            upscaler_backend: &mut self.config.upscaler_backend,
            upscaler_quality: &mut self.config.upscaler_quality,
            upscaler_sharpness: &mut self.config.upscaler_sharpness,
            frame_cap_mode: &mut self.config.frame_cap_mode,
            game_window_cfg: &mut self.config.game_window,
            hw_slots: &hw_slots,
        };
        let outcome = crate::game_window::show_launch_viewports(ctx, &mut self.title_windows, env);

        self.pending_surface_destroys
            .extend(outcome.pending_destroys);
        let removed_any = !outcome.to_remove.is_empty();
        let mut removed_teardowns: Vec<(LaunchTarget, Arc<AtomicBool>)> = Vec::new();
        for idx in outcome.to_remove.into_iter().rev() {
            let win = self.title_windows.remove(idx);
            let teardown_done = win.session.native_teardown_done();
            if !teardown_done.load(Ordering::Acquire) {
                self.pending_session_teardowns.push(PendingSessionTeardown {
                    locked_save_slot_id: win.session.locked_save_slot_id.clone(),
                    teardown_done: Arc::clone(&teardown_done),
                });
            }
            removed_teardowns.push((win.launch_target, teardown_done));
        }
        if removed_any && !self.deterministic {
            self.refresh_shader_cache_snapshot();
            self.refresh_save_overview();
        }
        if outcome.config_dirty && !self.deterministic {
            self.persist_config();
        }
        if outcome.exit_app {
            for entry in self.pending_surface_destroys.drain(..) {
                entry.wait_and_destroy(Duration::from_secs(2));
            }
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            return;
        }
        for target in outcome.restart_targets {
            let wait_for = removed_teardowns
                .iter()
                .find(|(removed, _)| launch_targets_match(removed, &target))
                .map(|(_, done)| Arc::clone(done));
            if let Some(done) = wait_for
                && !done.load(Ordering::Acquire)
            {
                self.pending_restarts.push(PendingRestartTarget {
                    target,
                    wait_for: done,
                });
            } else {
                self.launch_restart_target(target);
            }
        }
        if (!self.pending_session_teardowns.is_empty() || !self.pending_restarts.is_empty())
            && !self.deterministic
        {
            ctx.request_repaint_after(Duration::from_millis(50));
        }
    }
}

fn launch_targets_match(a: &LaunchTarget, b: &LaunchTarget) -> bool {
    match (a, b) {
        (LaunchTarget::HomebrewDemo, LaunchTarget::HomebrewDemo)
        | (LaunchTarget::Homebrew3dDemo, LaunchTarget::Homebrew3dDemo)
        | (LaunchTarget::Bench, LaunchTarget::Bench) => true,
        (LaunchTarget::Title(ea), LaunchTarget::Title(eb)) => ea.path == eb.path,
        _ => false,
    }
}

fn synthesize_launch_entry(path: &Path) -> LibraryEntry {
    let is_dir = path.is_dir();
    let display_name = if is_dir {
        path.file_name()
    } else {
        path.file_stem().or_else(|| path.file_name())
    }
    .and_then(|s| s.to_str())
    .filter(|s| !s.is_empty())
    .unwrap_or("Title")
    .to_string();
    LibraryEntry {
        display_name,
        path: path.to_path_buf(),
        kind: if is_dir {
            EntryKind::LooseDir
        } else {
            EntryKind::SzvdBase
        },
        logical_bytes: 0,
        container_bytes: 0,
        file_count: 0,
        dir_count: 0,
        whiteout_count: 0,
        chunk_size: 0,
        chunk_count: 0,
        zero_chunks: 0,
        raw_chunks: 0,
        zstd_chunks: 0,
        parent_ref_chunks: 0,
        root_hash_hex: if is_dir {
            "loose-dir".to_string()
        } else {
            String::new()
        },
        parent_root_hash_hex: String::new(),
        verify_status: VerifyStatus::Unverified,
        delta_overlays: Vec::new(),
    }
}
