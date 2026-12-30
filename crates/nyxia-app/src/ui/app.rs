use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use egui::{Margin, Ui};
use nyxia_os::HostGamepadPoller;

use super::{
    GameSaveOverviewSnapshot, NyxiaApp, PackerMode, SaveManagerModalState, SettingsSection, Tab,
};
use crate::artwork;
use crate::config::{
    self, ConfigStorageStatus, GameSaveConfig, LibraryViewMode, NyxiaConfig,
    resolve_portable_config_path,
};
use crate::game_window::{LaunchRequest, finalize_cli_launch_on_close, flush_caches_before_exit};
use crate::jobs::{JobCompletion, JobManager};
use crate::library::{LibraryKindFilter, VerifyStatus, synthetic_showcase_entries};
use crate::native_surface::PendingSurfaceDestroy;
use crate::save_slots::{
    EffectiveSaveLocation, SaveRootSource, SaveSlotPaths, resolve_active_slot_paths,
    resolve_effective_save_root_for_process, resolve_slot_paths,
};
use crate::smoke::{SmokeReport, VulkanDeviceSummary};
use crate::theme::{self, ThemeId, ThemePalette};
use crate::upscale::{FidelityFxProbeStatus, probe_fidelityfx_sdk};

impl NyxiaApp {
    /// Construct the live desktop application, loading `nyxia-config.json` from
    /// next to the executable and scanning configured library folders/files.
    #[must_use]
    pub fn new_live(
        cc: &eframe::CreationContext<'_>,
        pipeline_cache_path: Option<PathBuf>,
        shader_cache_path: Option<PathBuf>,
        save_dir_path: Option<PathBuf>,
        launch_request: Option<LaunchRequest>,
    ) -> Self {
        let config_path = resolve_portable_config_path();
        let (config, config_status, config_warnings) =
            config::load_config_with_warnings(&config_path);
        Self::sync_user_profile_to_hle(&config.user_profile);
        let palette = config.theme.palette();
        theme::apply_nyxia_theme(&cc.egui_ctx, &palette, false);

        let config_feedback = match &config_status {
            ConfigStorageStatus::InMemoryFallback { reason, .. } => {
                Some(Err(format!("Using in-memory defaults ({reason})")))
            }
            _ if !config_warnings.is_empty() => Some(Err(config_warnings.join(" "))),
            _ => None,
        };

        let mut jobs = JobManager::new();
        jobs.probe_devices_async();
        let bundled_bench_path = crate::bench::resolve_or_materialize_bench_szvd().ok();
        let mut scan_files = config.library_files.clone();
        if let Some(bench_path) = &bundled_bench_path
            && !scan_files.iter().any(|p| p == bench_path)
        {
            scan_files.push(bench_path.clone());
        }
        let library_scanning = !config.library_dirs.is_empty() || !scan_files.is_empty();
        if library_scanning {
            jobs.scan_library_async(config.library_dirs.clone(), scan_files);
        }
        let update_checking = config.check_updates_on_startup;
        if update_checking {
            jobs.check_updates_async(config.include_prereleases);
        }

        let (eff_pipeline_cache, eff_shader_cache) = crate::pipeline_cache::resolve_gui_cache_paths(
            config.shader_cache_enabled,
            pipeline_cache_path.clone(),
            shader_cache_path.clone(),
        );
        let shader_cache_snapshot = crate::pipeline_cache::inspect_disk_caches(
            eff_pipeline_cache.as_deref(),
            eff_shader_cache.as_deref(),
        );
        let save_overview =
            Self::compute_live_save_overview(save_dir_path.as_deref(), &config.game_saves);
        let save_custom_root_input = config
            .game_saves
            .custom_root
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_default();
        let launcher_started_at_unix = crate::discord_presence::current_unix_timestamp();
        let is_automated_probe = launch_request
            .as_ref()
            .is_some_and(|r| r.probe_summary_json.is_some());
        let discord_presence = (!is_automated_probe).then(|| {
            crate::discord_presence::DiscordPresenceHandle::spawn(
                config.discord_presence,
                launcher_started_at_unix,
            )
        });

        Self {
            active_tab: Tab::Library,
            settings_section: SettingsSection::Appearance,
            packer_chunk_kib: config.default_chunk_kib,
            packer_zstd_level: config.default_zstd_level,
            packer_threads: config.default_threads,
            packer_align_4k: config.align_4k,
            applied_theme: Some(config.theme),
            config,
            config_status,
            config_feedback,
            library_entries: Vec::new(),
            scan_warnings: Vec::new(),
            search_query: String::new(),
            kind_filter: LibraryKindFilter::All,
            new_dir_input: String::new(),
            inspect_entry: None,
            inspect_vfs: None,
            inspect_vfs_path: String::new(),
            inspect_vfs_entries: Vec::new(),
            inspect_vfs_err: None,
            title_windows: Vec::new(),
            pending_surface_destroys: Vec::new(),
            pending_session_teardowns: Vec::new(),
            pending_restarts: Vec::new(),
            next_session_id: 1,
            ffx_probe: probe_fidelityfx_sdk(),
            art_cache_dir: artwork::resolve_art_cache_dir(),
            art_textures: HashMap::new(),
            art_feedback: None,
            show_sgdb_key: false,
            packer_mode: PackerMode::Pack,
            pack_input_dir: String::new(),
            pack_output_szvd: String::new(),
            delta_base_szvd: String::new(),
            delta_updated_dir: String::new(),
            delta_output_szvd: String::new(),
            verify_target_szvd: String::new(),
            verify_base_szvd: String::new(),
            packer_validation_err: None,
            jobs,
            devices: Vec::new(),
            devices_probing: true,
            library_scanning,
            smoke_running: false,
            smoke_status: None,
            bundled_bench_path,
            update_checking,
            update_status: None,
            update_action_err: None,
            deterministic: false,
            pipeline_cache_path,
            shader_cache_path,
            save_dir_path,
            pending_launch: launch_request,
            shader_cache_snapshot,
            shader_cache_feedback: None,
            save_overview,
            save_custom_root_input,
            save_new_slot_label: String::new(),
            save_rename_slot_id: None,
            save_rename_label_input: String::new(),
            save_pending_delete_slot_id: None,
            save_settings_feedback: None,
            save_manager: SaveManagerModalState::default(),
            capturing_control: None,
            controls_feedback: None,
            gamepad_poller: HostGamepadPoller::new(),
            window_chrome: super::chrome::WindowChromeState::default(),
            discord_presence,
            launcher_started_at_unix,
        }
    }

    /// Construct a deterministic synthetic showcase state for `--dump-ui-png`
    /// golden PNG regression tests (zero real titles, network calls, or host GPUs).
    #[must_use]
    pub fn new_showcase(tab: Tab, theme_id: ThemeId) -> Self {
        let mut jobs = JobManager::new();
        let mut entries = synthetic_showcase_entries();
        match tab {
            Tab::Library => {
                entries[1].verify_status = VerifyStatus::Verifying;
                jobs.active_job = Some(crate::jobs::synthetic_showcase_verify_job());
            }
            Tab::Packer => {
                jobs.active_job = Some(crate::jobs::synthetic_showcase_job());
            }
            Tab::Settings => {}
        }

        let showcase_cfg = NyxiaConfig {
            version: config::CONFIG_VERSION,
            library_dirs: vec![PathBuf::from("./library")],
            library_files: vec![PathBuf::from("./standalone/demo_disc.szvd")],
            theme: theme_id,
            library_view: LibraryViewMode::default(),
            allow_online_art: false,
            steamgriddb_api_key: String::new(),
            default_chunk_kib: 128,
            default_zstd_level: 3,
            default_threads: 8,
            align_4k: false,
            selected_device: 0,
            ..NyxiaConfig::default()
        };

        let devices = vec![VulkanDeviceSummary {
            index: 0,
            name: "Reference Vulkan 1.3 GPU Adapter (Portable Profile)".to_string(),
            vendor_id: 0x1002,
            device_id: 0x744C,
            api_version: (1, 3),
            driver_version: (24, 1),
            unified_memory: false,
            memory_budget_mib: 16384,
            timeline_fences: true,
            dynamic_rendering: true,
        }];

        let smoke_status = Some(Ok(SmokeReport {
            adapter_name: "Reference Vulkan 1.3 GPU Adapter (Portable Profile)".to_string(),
            lanes: 64,
            spirv_words: 78,
            validation_errors: 0,
            elapsed_ms: 4.20,
        }));

        Self {
            active_tab: tab,
            settings_section: SettingsSection::Appearance,
            packer_chunk_kib: showcase_cfg.default_chunk_kib,
            packer_zstd_level: showcase_cfg.default_zstd_level,
            packer_threads: showcase_cfg.default_threads,
            packer_align_4k: showcase_cfg.align_4k,
            config: showcase_cfg,
            config_status: ConfigStorageStatus::PortableLoaded(PathBuf::from(
                "./nyxia-config.json",
            )),
            config_feedback: Some(Ok(
                "Portable configuration ready beside executable.".to_string()
            )),
            library_entries: entries,
            scan_warnings: Vec::new(),
            search_query: String::new(),
            kind_filter: LibraryKindFilter::All,
            new_dir_input: "./homebrew_packs".to_string(),
            inspect_entry: None,
            inspect_vfs: None,
            inspect_vfs_path: String::new(),
            inspect_vfs_entries: Vec::new(),
            inspect_vfs_err: None,
            title_windows: Vec::new(),
            pending_surface_destroys: Vec::new(),
            pending_session_teardowns: Vec::new(),
            pending_restarts: Vec::new(),
            next_session_id: 1,
            ffx_probe: FidelityFxProbeStatus::MissingSdk {
                searched_dir: Some(PathBuf::from("./fidelityfx")),
            },
            art_cache_dir: PathBuf::from("./art-cache"),
            art_textures: HashMap::new(),
            art_feedback: None,
            show_sgdb_key: false,
            packer_mode: PackerMode::Pack,
            pack_input_dir: "./samples/homebrew_demo".to_string(),
            pack_output_szvd: "./library/homebrew_demo.szvd".to_string(),
            delta_base_szvd: "./library/homebrew_sample.szvd".to_string(),
            delta_updated_dir: "./samples/homebrew_sample_v1_2".to_string(),
            delta_output_szvd: "./library/homebrew_v1.2_patch.szvd".to_string(),
            verify_target_szvd: "./library/homebrew_sample.szvd".to_string(),
            verify_base_szvd: String::new(),
            packer_validation_err: None,
            jobs,
            devices,
            devices_probing: false,
            library_scanning: false,
            smoke_running: false,
            smoke_status,
            bundled_bench_path: None,
            update_checking: false,
            update_status: None,
            update_action_err: None,
            deterministic: true,
            applied_theme: None,
            pipeline_cache_path: None,
            shader_cache_path: None,
            save_dir_path: None,
            pending_launch: None,
            shader_cache_snapshot: crate::pipeline_cache::DiskCacheSnapshot::default(),
            shader_cache_feedback: None,
            save_overview: Self::showcase_save_overview(),
            save_custom_root_input: String::new(),
            save_new_slot_label: String::new(),
            save_rename_slot_id: None,
            save_rename_label_input: String::new(),
            save_pending_delete_slot_id: None,
            save_settings_feedback: None,
            save_manager: SaveManagerModalState::default(),
            capturing_control: None,
            controls_feedback: None,
            gamepad_poller: HostGamepadPoller::new(),
            window_chrome: super::chrome::WindowChromeState::default(),
            discord_presence: None,
            launcher_started_at_unix: 0,
        }
    }

    pub(super) fn compute_live_save_overview(
        cli_save_dir: Option<&Path>,
        game_saves: &GameSaveConfig,
    ) -> GameSaveOverviewSnapshot {
        let location = resolve_effective_save_root_for_process(cli_save_dir, game_saves, true);
        let display_root = match &location {
            EffectiveSaveLocation::Persistent { root, .. } => root.display().to_string(),
            EffectiveSaveLocation::Ephemeral { .. } => "Ephemeral (in-memory only)".to_string(),
        };
        let mut total_used_bytes = 0u64;
        let mut total_containers = 0usize;
        let mut total_blobs = 0usize;
        if let Some(root) = location.root() {
            for slot in &game_saves.slots {
                if let Ok(paths) = resolve_slot_paths(root, &slot.id)
                    && let Ok(inv) = nyxia_hle::browse_gamesave_root(&paths.gamesave_dir)
                {
                    total_used_bytes = total_used_bytes.saturating_add(inv.used_bytes);
                    total_containers = total_containers.saturating_add(inv.total_containers());
                    total_blobs = total_blobs.saturating_add(inv.total_blobs());
                }
            }
        }
        GameSaveOverviewSnapshot {
            location,
            display_root,
            total_used_bytes,
            total_containers,
            total_blobs,
        }
    }

    pub(super) fn showcase_save_overview() -> GameSaveOverviewSnapshot {
        GameSaveOverviewSnapshot {
            location: EffectiveSaveLocation::Persistent {
                root: PathBuf::from("<default save folder>"),
                source: SaveRootSource::PlatformDefault,
            },
            display_root: "<default save folder>".to_string(),
            total_used_bytes: 262_144,
            total_containers: 2,
            total_blobs: 4,
        }
    }

    pub(super) fn refresh_save_overview(&mut self) {
        if self.deterministic {
            return;
        }
        self.save_overview = Self::compute_live_save_overview(
            self.save_dir_path.as_deref(),
            &self.config.game_saves,
        );
        if self.save_manager.open {
            self.refresh_save_manager_inventory();
        }
    }

    pub(super) fn resolve_launch_save_slot_paths(&self) -> Option<SaveSlotPaths> {
        if self.deterministic {
            return None;
        }
        let location = resolve_effective_save_root_for_process(
            self.save_dir_path.as_deref(),
            &self.config.game_saves,
            true,
        );
        resolve_active_slot_paths(&location, &self.config.game_saves)
            .ok()
            .flatten()
    }

    pub(super) fn has_active_title_session(&self) -> bool {
        !self.title_windows.is_empty()
            || !self.pending_session_teardowns.is_empty()
            || !self.pending_restarts.is_empty()
    }

    pub(super) fn locked_save_slot_id(&self) -> Option<&str> {
        self.title_windows
            .iter()
            .find_map(|w| w.session.locked_save_slot_id.as_deref())
            .or_else(|| {
                self.pending_session_teardowns
                    .iter()
                    .find_map(|t| t.locked_save_slot_id.as_deref())
            })
    }

    /// Prune completed async guest teardowns and collect any deferred restart
    /// targets whose prior session has finished shutting down.
    ///
    /// Returns `(any_teardown_completed, ready_restart_targets)`.
    pub(super) fn poll_pending_session_teardowns(
        &mut self,
    ) -> (bool, Vec<crate::game_window::LaunchTarget>) {
        let before = self.pending_session_teardowns.len();
        self.pending_session_teardowns.retain(|entry| {
            !entry
                .teardown_done
                .load(std::sync::atomic::Ordering::Acquire)
        });
        let any_completed = self.pending_session_teardowns.len() < before;

        let mut ready_restarts = Vec::new();
        let mut still_waiting = Vec::with_capacity(self.pending_restarts.len());
        for entry in self.pending_restarts.drain(..) {
            if entry.wait_for.load(std::sync::atomic::Ordering::Acquire) {
                ready_restarts.push(entry.target);
            } else {
                still_waiting.push(entry);
            }
        }
        self.pending_restarts = still_waiting;
        (any_completed, ready_restarts)
    }

    #[must_use]
    pub fn palette(&self) -> ThemePalette {
        self.config.theme.palette()
    }

    pub(super) fn ensure_theme_applied(&mut self, ctx: &egui::Context) {
        if self.applied_theme != Some(self.config.theme) {
            let p = self.palette();
            theme::apply_nyxia_theme(ctx, &p, self.deterministic);
            if !self.deterministic {
                let icon = artwork::build_nx_window_icon(&p);
                ctx.send_viewport_cmd(egui::ViewportCommand::Icon(Some(Arc::new(icon))));
            }
            self.applied_theme = Some(self.config.theme);
        }
    }

    /// Render the complete Nyxia UI into `ctx` (used by headless PNG capture
    /// and shared with [`eframe::App::ui`]).
    pub fn render_ui(&mut self, ctx: &egui::Context) {
        self.ensure_theme_applied(ctx);
        ctx.root_ui(|ui| self.render_ui_in(ui));
    }

    /// Render the Nyxia UI inside a root [`egui::Ui`].
    pub fn render_ui_in(&mut self, ui: &mut Ui) {
        self.ensure_theme_applied(ui.ctx());

        if !self.deterministic {
            self.poll_background(ui.ctx());
            self.handle_drag_and_drop(ui.ctx());
            if let Some(req) = self.pending_launch.take() {
                self.start_launch_request(req);
            }
            self.sync_discord_presence();
        }

        let palette = self.palette();
        self.render_sidebar(ui, &palette);
        if self.active_tab == Tab::Settings {
            self.render_settings_rail(ui, &palette);
        }
        if self.active_tab != Tab::Settings || self.settings_section != SettingsSection::Controls {
            self.capturing_control = None;
        }
        self.render_window_chrome_bar(ui, &palette);

        let central_margin = if self.active_tab == Tab::Settings {
            Margin {
                left: 24,
                right: 24,
                top: 6,
                bottom: 18,
            }
        } else {
            Margin {
                left: 22,
                right: 22,
                top: 6,
                bottom: 18,
            }
        };

        egui::CentralPanel::default()
            .frame(
                egui::Frame::NONE
                    .fill(palette.bg_canvas)
                    .inner_margin(central_margin),
            )
            .show(ui, |ui| {
                self.render_update_banner(ui, &palette);
                match self.active_tab {
                    Tab::Library => self.render_library_tab(ui, &palette),
                    Tab::Packer => self.render_packer_tab(ui, &palette),
                    Tab::Settings => self.render_settings_tab(ui, &palette),
                }
            });

        self.render_modals(ui.ctx(), &palette);
        if !self.deterministic {
            self.render_drop_overlay(ui.ctx(), &palette);
            self.render_window_chrome_overlay(ui.ctx(), &palette);
        }
    }

    fn poll_background(&mut self, ctx: &egui::Context) {
        let poll = self.jobs.poll();
        if let Some(devs) = poll.probed_devices {
            self.devices = devs;
            self.devices_probing = false;
        }
        if let Some(res) = poll.smoke_result {
            self.smoke_running = false;
            self.smoke_status = Some(res);
        }
        if let Some(scan) = poll.library_scanned {
            self.library_entries = scan.entries;
            self.scan_warnings = scan.warnings;
            self.library_scanning = false;
            self.jobs
                .resolve_local_art_async(self.library_entries.clone(), self.art_cache_dir.clone());
        }
        for (path, art) in poll.art_ready {
            self.upload_art_texture(ctx, &path, &art);
        }
        if let Some(summary) = poll.art_batch_done {
            self.art_feedback = Some(summary);
        }
        if let Some(res) = poll.update_checked {
            self.update_checking = false;
            self.update_status = Some(res);
            self.update_action_err = None;
        }
        if let Some(res) = poll.update_installed {
            match res {
                Ok(new_exe) => match std::process::Command::new(&new_exe).spawn() {
                    Ok(_) => {
                        ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                    }
                    Err(e) => {
                        self.update_action_err =
                            Some(format!("Update installed, but relaunch failed: {e}"));
                    }
                },
                Err(err) => {
                    self.update_action_err = Some(err);
                }
            }
        }
        if let Some((Some(verified_path), completion)) = poll.verify_done
            && let Some(entry) = self
                .library_entries
                .iter_mut()
                .find(|e| e.path == verified_path)
        {
            entry.verify_status = match completion {
                JobCompletion::Success(_) => VerifyStatus::Verified {
                    root_prefix: entry.root_hash_prefix().to_string(),
                },
                JobCompletion::Cancelled => VerifyStatus::Unverified,
                JobCompletion::Error(e) => VerifyStatus::Failed(e),
            };
        }

        if self.jobs.is_job_running()
            || self.jobs.is_art_fetching()
            || self.jobs.is_update_installing()
            || self.smoke_running
            || self.devices_probing
            || self.library_scanning
            || self.update_checking
        {
            ctx.request_repaint_after(Duration::from_millis(50));
        }
    }

    pub(super) fn sync_user_profile_to_hle(profile: &config::UserProfileConfig) {
        nyxia_hle::set_local_user_profile(nyxia_hle::LocalUserProfile {
            gamertag: profile.gamertag.clone(),
            xuid: profile.xuid,
            local_id: nyxia_hle::DEFAULT_USER_LOCAL_ID,
        });
    }

    pub(super) fn persist_config(&mut self) {
        self.config.default_chunk_kib = self.packer_chunk_kib;
        self.config.default_zstd_level = self.packer_zstd_level;
        self.config.default_threads = self.packer_threads;
        self.config.align_4k = self.packer_align_4k;
        self.config.user_profile.normalize();
        if !self.deterministic {
            Self::sync_user_profile_to_hle(&self.config.user_profile);
        }
        let path = self.config_status.path().to_path_buf();
        match config::save_config(&path, &self.config) {
            Ok(()) => {
                self.config_status = ConfigStorageStatus::PortableLoaded(path.clone());
                self.config_feedback = Some(Ok(format!("Saved {}", path.display())));
            }
            Err(err) => {
                self.config_status = ConfigStorageStatus::InMemoryFallback {
                    path,
                    reason: err.clone(),
                };
                self.config_feedback = Some(Err(format!("Using in-memory defaults: {err}")));
            }
        }
    }

    pub(super) fn set_discord_presence_mode(&mut self, mode: config::DiscordPresenceMode) {
        if self.config.discord_presence != mode {
            self.config.discord_presence = mode;
            if let Some(handle) = &self.discord_presence {
                handle.set_mode(mode);
            }
            if !self.deterministic {
                self.persist_config();
            }
        }
    }

    pub(super) fn sync_discord_presence(&self) {
        let Some(handle) = &self.discord_presence else {
            return;
        };
        let desired = self.compute_discord_presence_state();
        handle.set_state(desired);
    }

    pub(super) fn compute_discord_presence_state(&self) -> crate::discord_presence::PresenceState {
        use crate::discord_presence::PresenceState;
        use crate::runtime::RuntimeState;

        for win in self.title_windows.iter().rev() {
            let state = win
                .session
                .state
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .clone();
            match state {
                RuntimeState::Running { .. } => {
                    let title = win.session.presence_title();
                    let started_at_unix = win.session.session_started_at_unix();
                    if win.session.frame_sink.frame_count() > 0 {
                        return PresenceState::Running {
                            title,
                            started_at_unix,
                        };
                    }
                    return PresenceState::Loading {
                        title,
                        started_at_unix,
                    };
                }
                RuntimeState::Starting => {
                    return PresenceState::Loading {
                        title: win.session.presence_title(),
                        started_at_unix: win.session.session_started_at_unix(),
                    };
                }
                RuntimeState::Diagnostics(_) | RuntimeState::Failed(_) | RuntimeState::Stopped => {}
            }
        }

        PresenceState::Launcher {
            started_at_unix: self.launcher_started_at_unix,
        }
    }

    pub(super) fn set_theme(&mut self, ctx: &egui::Context, new_theme: ThemeId) {
        if self.config.theme != new_theme {
            self.config.theme = new_theme;
            self.applied_theme = None;
            self.ensure_theme_applied(ctx);
            if !self.deterministic {
                self.persist_config();
            }
        }
    }
}

impl Drop for NyxiaApp {
    fn drop(&mut self) {
        for mut win in self.title_windows.drain(..) {
            if let Some(surface) = &mut win.native_surface {
                surface.detach_to_hidden_popup();
            }
            win.readback_guard = None;
            win.session.note_stop_reason("app_exit");
            // The app is closing: the process ends under whatever the title still runs.
            win.session.frame_sink.request_exit();
            if win.launch_cli.is_some() {
                finalize_cli_launch_on_close(&mut win, false);
            } else {
                win.session.stop();
                flush_caches_before_exit(&win.session);
            }
            if let Some(surface) = win.native_surface.take() {
                self.pending_surface_destroys
                    .push(PendingSurfaceDestroy::new(
                        surface,
                        win.session.native_teardown_done(),
                    ));
            }
        }
        for entry in self.pending_surface_destroys.drain(..) {
            entry.wait_and_destroy(Duration::from_secs(2));
        }
        // Explicitly drop Rich Presence last so the worker sends its best-effort clear before exit.
        self.discord_presence.take();
    }
}

impl eframe::App for NyxiaApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.render_ui_in(ui);
    }
}
