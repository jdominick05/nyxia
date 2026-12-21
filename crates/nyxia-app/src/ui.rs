//! Interactive and headless-capable `egui` UI for Nyxia.
//!
//! [`NyxiaApp`] implements both [`eframe::App`] (for the live desktop window)
//! and [`NyxiaApp::render_ui`] (for deterministic headless PNG captures).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use egui::{
    Align2, Color32, ColorImage, CornerRadius, Image, Margin, ProgressBar, RichText, ScrollArea,
    Stroke, TextEdit, TextureHandle, TextureOptions, Ui, Vec2, ViewportBuilder, ViewportId, Window,
};
use nyxia_os::{GamepadState, HostGamepadPoller, MAX_GAMEPAD_SLOTS, merge_gamepad_with_keyboard};
use nyxia_vfs::{SzvdOptions, TitleVfs, VfsDirEntry, VfsNodeKind};

use crate::artwork::{self, DecodedArt};
use crate::bench::{BenchPage, BenchSessionSettings, BenchSuiteReport};
use crate::config::{
    self, ConfigStorageStatus, LibraryViewMode, NyxiaConfig, default_thread_count,
    resolve_portable_config_path,
};
use crate::demo3d::Demo3dSettings;
use crate::jobs::{ActiveJobState, JobCompletion, JobManager};
use crate::library::{
    self, EntryKind, LibraryEntry, LibraryKindFilter, VerifyStatus, format_iec_bytes,
    synthetic_showcase_entries,
};
use crate::runtime::{DEMO_HEIGHT, DEMO_WIDTH, LaunchSession, RuntimeState};
use crate::smoke::{SmokeReport, VulkanDeviceSummary};
use crate::theme::{self, AnimatedButton, ButtonVariant, ThemeId, ThemePalette};
use crate::updater::{self, UpdateCheckOutcome};
use crate::upscale::{
    FidelityFxProbeStatus, FrameCapMode, Fsr4Tier, UpscalerBackend, UpscalerQuality,
    probe_fidelityfx_sdk,
};
use crate::version;

/// Primary navigation tabs in the Nyxia desktop shell.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tab {
    Library,
    Packer,
    Settings,
}

/// Active operation mode inside the `.szvd` Packer & Delta Manager tab.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PackerMode {
    Pack,
    Delta,
    Verify,
}

impl PackerMode {
    #[must_use]
    const fn label(self) -> &'static str {
        match self {
            Self::Pack => "Pack Folder -> .szvd",
            Self::Delta => "Create Delta Patch",
            Self::Verify => "Verify .szvd",
        }
    }
}

/// State for a dedicated popped-out native OS window hosting one launched title session.
pub struct TitleWindowSession {
    pub session_id: u64,
    pub viewport_id: ViewportId,
    pub session: LaunchSession,
    _readback_guard: nyxia_d3d12::dxgi::FrameSinkReadbackGuard,
    pub texture: Option<TextureHandle>,
    pub last_frame_index: Option<u64>,
    pub fps_ema: f32,
    pub last_frame_instant: Option<Instant>,
    pub show_runtime_logs: bool,
    pub bench_report: Option<BenchSuiteReport>,
    pub bench_report_status: Option<Result<String, String>>,
    pub bench_report_running: bool,
    bench_report_rx: Option<std::sync::mpsc::Receiver<Result<BenchSuiteReport, String>>>,
    pub open_issue_status: Option<Result<String, String>>,
    pub prev_gamepad_buttons: u32,
}

impl TitleWindowSession {
    fn new(session_id: u64, session: LaunchSession) -> Self {
        let readback_guard = session.frame_sink.acquire_continuous_readback();
        Self {
            session_id,
            viewport_id: ViewportId::from_hash_of(("nyxia_title_viewport", session_id)),
            session,
            _readback_guard: readback_guard,
            texture: None,
            last_frame_index: None,
            fps_ema: 0.0,
            last_frame_instant: None,
            show_runtime_logs: false,
            bench_report: None,
            bench_report_status: None,
            bench_report_running: false,
            bench_report_rx: None,
            open_issue_status: None,
            prev_gamepad_buttons: 0,
        }
    }
}

/// Validate that `url` is a clean `https://` URL without shell/control characters.
pub fn validate_https_url(url: &str) -> Result<&str, String> {
    let rest = url
        .strip_prefix("https://")
        .ok_or_else(|| "Only https:// URLs are permitted".to_string())?;
    let host = rest.split(['/', '?', '#']).next().unwrap_or("");
    if host.is_empty() {
        return Err("URL host must not be empty".to_string());
    }
    for ch in url.chars() {
        if ch.is_ascii_control() || ch.is_whitespace() {
            return Err("URL contains invalid control or whitespace characters".to_string());
        }
        if matches!(ch, '"' | '\'' | '`' | '\\') {
            return Err(format!("URL contains disallowed character '{ch}'"));
        }
    }
    Ok(url)
}

/// Open an external `https://` URL in the user's default browser without invoking a shell.
pub fn open_external_https_url(url: &str) -> Result<(), String> {
    let validated = validate_https_url(url)?;

    #[cfg(target_os = "windows")]
    let spawn_res = std::process::Command::new("rundll32.exe")
        .args(["url.dll,FileProtocolHandler", validated])
        .spawn();

    #[cfg(target_os = "linux")]
    let spawn_res = std::process::Command::new("xdg-open")
        .arg(validated)
        .spawn();

    #[cfg(target_os = "macos")]
    let spawn_res = std::process::Command::new("open").arg(validated).spawn();

    #[cfg(not(any(target_os = "windows", target_os = "linux", target_os = "macos")))]
    let spawn_res: std::io::Result<std::process::Child> = Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "unsupported platform for external URL launch",
    ));

    spawn_res
        .map(|_| ())
        .map_err(|e| format!("Failed to launch browser: {e}"))
}

/// Main Nyxia application state shared between live `eframe` and headless PNG dumps.
pub struct NyxiaApp {
    pub active_tab: Tab,
    pub config: NyxiaConfig,
    pub config_status: ConfigStorageStatus,
    pub config_feedback: Option<Result<String, String>>,

    // Library state
    pub library_entries: Vec<LibraryEntry>,
    pub scan_warnings: Vec<String>,
    pub search_query: String,
    pub kind_filter: LibraryKindFilter,
    pub new_dir_input: String,
    pub inspect_entry: Option<LibraryEntry>,
    pub inspect_vfs: Option<Arc<dyn TitleVfs>>,
    pub inspect_vfs_path: String,
    pub inspect_vfs_entries: Vec<VfsDirEntry>,
    pub inspect_vfs_err: Option<String>,
    pub title_windows: Vec<TitleWindowSession>,
    next_session_id: u64,
    pub ffx_probe: FidelityFxProbeStatus,

    // Cover artwork state
    pub art_cache_dir: PathBuf,
    pub art_textures: HashMap<PathBuf, TextureHandle>,
    pub art_feedback: Option<String>,
    pub show_sgdb_key: bool,

    // Packer / Converter state
    pub packer_mode: PackerMode,
    pub pack_input_dir: String,
    pub pack_output_szvd: String,
    pub delta_base_szvd: String,
    pub delta_updated_dir: String,
    pub delta_output_szvd: String,
    pub verify_target_szvd: String,
    pub verify_base_szvd: String,
    pub packer_chunk_kib: u32,
    pub packer_zstd_level: i32,
    pub packer_threads: usize,
    pub packer_align_4k: bool,
    pub packer_validation_err: Option<String>,

    // Background workers & GPU diagnostics
    pub jobs: JobManager,
    pub devices: Vec<VulkanDeviceSummary>,
    pub devices_probing: bool,
    pub library_scanning: bool,
    pub smoke_running: bool,
    pub smoke_status: Option<Result<SmokeReport, String>>,
    pub bundled_bench_path: Option<PathBuf>,
    pub update_checking: bool,
    pub update_status: Option<Result<UpdateCheckOutcome, String>>,
    pub update_action_err: Option<String>,

    // Deterministic capture mode disables background probing/timers for golden PNGs.
    deterministic: bool,
    applied_theme: Option<ThemeId>,
    pipeline_cache_path: Option<PathBuf>,
    shader_cache_path: Option<PathBuf>,
    shader_cache_snapshot: crate::pipeline_cache::DiskCacheSnapshot,
    shader_cache_feedback: Option<String>,
    gamepad_poller: HostGamepadPoller,
}

impl NyxiaApp {
    /// Construct the live desktop application, loading `nyxia-config.json` from
    /// next to the executable and scanning configured library folders/files.
    #[must_use]
    pub fn new_live(
        cc: &eframe::CreationContext<'_>,
        pipeline_cache_path: Option<PathBuf>,
        shader_cache_path: Option<PathBuf>,
    ) -> Self {
        let config_path = resolve_portable_config_path();
        let (config, config_status) = config::load_config(&config_path);
        let palette = config.theme.palette();
        theme::apply_nyxia_theme(&cc.egui_ctx, &palette, false);

        let config_feedback = match &config_status {
            ConfigStorageStatus::InMemoryFallback { reason, .. } => {
                Some(Err(format!("In-memory defaults ({reason})")))
            }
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

        Self {
            active_tab: Tab::Library,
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
            shader_cache_snapshot,
            shader_cache_feedback: None,
            gamepad_poller: HostGamepadPoller::new(),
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
            next_session_id: 1,
            ffx_probe: FidelityFxProbeStatus::MissingSdk {
                searched_dirs: vec![PathBuf::from("./fidelityfx")],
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
            shader_cache_snapshot: crate::pipeline_cache::DiskCacheSnapshot::default(),
            shader_cache_feedback: None,
            gamepad_poller: HostGamepadPoller::new(),
        }
    }

    #[must_use]
    pub fn palette(&self) -> ThemePalette {
        self.config.theme.palette()
    }

    fn ensure_theme_applied(&mut self, ctx: &egui::Context) {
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
        }

        let palette = self.palette();
        self.render_sidebar(ui, &palette);

        egui::CentralPanel::default()
            .frame(
                egui::Frame::NONE
                    .fill(palette.bg_canvas)
                    .inner_margin(Margin::symmetric(22, 18)),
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

    fn upload_art_texture(&mut self, ctx: &egui::Context, path: &Path, art: &DecodedArt) {
        let tex_name = format!("cover:{}", path.to_string_lossy());
        let handle = ctx.load_texture(tex_name, art.to_color_image(), TextureOptions::LINEAR);
        self.art_textures.insert(path.to_path_buf(), handle);
    }

    fn handle_drag_and_drop(&mut self, ctx: &egui::Context) {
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

    fn render_drop_overlay(&self, ctx: &egui::Context, palette: &ThemePalette) {
        let hovering = ctx.input(|i| !i.raw.hovered_files.is_empty());
        if !hovering {
            return;
        }
        let message = if self.active_tab == Tab::Packer {
            "Drop folder or .szvd file to populate Packer input"
        } else {
            "Drop .szvd files or title folders to add to Nyxia Library"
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
                            RichText::new(message)
                                .size(14.0)
                                .strong()
                                .color(palette.accent_soft),
                        );
                    });
            });
    }

    fn rescan_library(&mut self) {
        if self.deterministic || self.library_scanning {
            return;
        }
        self.library_scanning = true;
        let mut scan_files = self.config.library_files.clone();
        if let Some(bench_path) = &self.bundled_bench_path
            && !scan_files.iter().any(|p| p == bench_path)
        {
            scan_files.push(bench_path.clone());
        }
        self.jobs
            .scan_library_async(self.config.library_dirs.clone(), scan_files);
    }

    fn persist_config(&mut self) {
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
                self.config_feedback = Some(Err(format!("In-memory only: {err}")));
            }
        }
    }

    fn set_theme(&mut self, ctx: &egui::Context, new_theme: ThemeId) {
        if self.config.theme != new_theme {
            self.config.theme = new_theme;
            self.applied_theme = None;
            self.ensure_theme_applied(ctx);
            if !self.deterministic {
                self.persist_config();
            }
        }
    }

    fn pick_and_add_library_folder(&mut self) {
        if self.deterministic {
            return;
        }
        if let Some(dir) = rfd::FileDialog::new()
            .set_title("Select Title Library Folder")
            .pick_folder()
        {
            if !self.config.library_dirs.contains(&dir) {
                self.config.library_dirs.push(dir);
                self.persist_config();
                self.rescan_library();
            }
        }
    }

    fn pick_and_add_szvd_file(&mut self) {
        if self.deterministic {
            return;
        }
        if let Some(file) = rfd::FileDialog::new()
            .set_title("Select .szvd Virtual Disk")
            .add_filter("SZVD Virtual Disk", &["szvd"])
            .pick_file()
        {
            if !self.config.library_files.contains(&file) {
                self.config.library_files.push(file);
                self.persist_config();
                self.rescan_library();
            }
        }
    }

    fn pick_and_set_entry_art(&mut self, ctx: &egui::Context, entry: &LibraryEntry) {
        if self.deterministic {
            return;
        }
        if let Some(file) = rfd::FileDialog::new()
            .set_title(format!("Select Cover Art for {}", entry.display_name))
            .add_filter("Images", &["png", "jpg", "jpeg", "webp"])
            .pick_file()
        {
            match artwork::set_custom_art_from_file(&self.art_cache_dir, entry, &file) {
                Ok(art) => {
                    self.upload_art_texture(ctx, &entry.path, &art);
                    self.art_feedback =
                        Some(format!("Updated cover art for {}.", entry.display_name));
                }
                Err(err) => {
                    self.art_feedback = Some(format!("Failed to set art: {err}"));
                }
            }
        }
    }

    fn trigger_fetch_art_for(&mut self, entries: Vec<LibraryEntry>) {
        if self.deterministic {
            return;
        }
        if !self.config.allow_online_art {
            self.art_feedback =
                Some("Online cover art fetch is disabled in Settings (Cover Art).".to_string());
            return;
        }
        self.art_feedback = None;
        self.jobs.fetch_online_art_async(
            entries,
            self.art_cache_dir.clone(),
            self.config.steamgriddb_api_key.clone(),
        );
    }

    fn open_inspect_modal(&mut self, entry: LibraryEntry) {
        self.inspect_vfs = None;
        self.inspect_vfs_path.clear();
        self.inspect_vfs_entries.clear();
        self.inspect_vfs_err = None;
        if !self.deterministic {
            match library::open_entry_vfs(&entry) {
                Ok(vfs) => {
                    let vfs: Arc<dyn TitleVfs> = Arc::from(vfs);
                    match library::list_vfs_children(vfs.as_ref(), "") {
                        Ok(items) => self.inspect_vfs_entries = items,
                        Err(err) => self.inspect_vfs_err = Some(err),
                    }
                    self.inspect_vfs = Some(vfs);
                }
                Err(err) => self.inspect_vfs_err = Some(err),
            }
        }
        self.inspect_entry = Some(entry);
    }

    fn navigate_inspect_vfs(&mut self, new_path: String) {
        let Some(vfs) = &self.inspect_vfs else {
            return;
        };
        match library::list_vfs_children(vfs.as_ref(), &new_path) {
            Ok(items) => {
                self.inspect_vfs_path = new_path;
                self.inspect_vfs_entries = items;
                self.inspect_vfs_err = None;
            }
            Err(err) => {
                self.inspect_vfs_err = Some(err);
            }
        }
    }

    fn render_sidebar(&mut self, ui: &mut Ui, palette: &ThemePalette) {
        egui::Panel::left("nyxia_sidebar")
            .resizable(false)
            .exact_size(214.0)
            .show_separator_line(false)
            .frame(
                egui::Frame::NONE
                    .fill(palette.bg_sidebar)
                    .stroke(Stroke::new(1.0, palette.border_subtle))
                    .inner_margin(Margin::symmetric(14, 18)),
            )
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    theme::paint_nx_badge(ui, 40.0, palette);
                    ui.add_space(4.0);
                    ui.vertical(|ui| {
                        ui.spacing_mut().item_spacing.y = 1.0;
                        ui.label(
                            RichText::new("NYXIA")
                                .size(20.0)
                                .strong()
                                .color(palette.text_primary),
                        );
                        ui.label(
                            RichText::new("XBOX SERIES X|S")
                                .size(9.5)
                                .strong()
                                .color(palette.accent_bright),
                        );
                    });
                });

                ui.add_space(12.0);
                let (line_rect, _) = ui.allocate_exact_size(
                    Vec2::new(ui.available_width(), 2.0),
                    egui::Sense::hover(),
                );
                ui.painter().rect_filled(line_rect, 1.0, palette.border);
                ui.add_space(12.0);

                ui.label(
                    RichText::new("NAVIGATION")
                        .size(10.0)
                        .strong()
                        .color(palette.text_muted),
                );
                ui.add_space(4.0);

                self.nav_button(
                    ui,
                    palette,
                    Tab::Library,
                    "Game Library",
                    "Browse .szvd & folders",
                );
                ui.add_space(4.0);
                self.nav_button(
                    ui,
                    palette,
                    Tab::Packer,
                    ".szvd Packer",
                    "Compress, delta & verify",
                );
                ui.add_space(4.0);
                self.nav_button(
                    ui,
                    palette,
                    Tab::Settings,
                    "Settings",
                    "Themes, config & GPU",
                );

                ui.with_layout(egui::Layout::bottom_up(egui::Align::Min), |ui| {
                    ui.add_space(2.0);
                    ui.label(
                        RichText::new("Gantry VkHost · Vulkan 1.3")
                            .size(10.5)
                            .color(palette.text_muted),
                    );
                    ui.label(
                        RichText::new(self.config_status.summary_label())
                            .size(10.5)
                            .color(palette.text_secondary),
                    );
                    ui.add_space(6.0);

                    let toggle_label = if self.config.theme.is_dark() {
                        "Switch to Light Theme"
                    } else {
                        "Switch to Dark Theme"
                    };
                    if ui
                        .add(
                            theme::animated_button(toggle_label, palette)
                                .min_size(Vec2::new(ui.available_width(), 26.0)),
                        )
                        .clicked()
                    {
                        let next = self.config.theme.toggled_dark_light();
                        self.set_theme(ui.ctx(), next);
                    }

                    ui.add_space(6.0);
                    ui.horizontal(|ui| {
                        theme::pill_badge(
                            ui,
                            "PORTABLE",
                            palette.accent_soft_bg,
                            palette.accent_soft,
                            palette.border,
                        );
                        let sha_hint = if self.deterministic {
                            "showcase"
                        } else {
                            version::GIT_SHA
                        };
                        let target_hint = if self.deterministic {
                            "portable"
                        } else {
                            std::env::consts::OS
                        };
                        ui.scope(|ui| {
                            theme::pill_badge(
                                ui,
                                version::display_version(),
                                palette.badge_warn_bg,
                                palette.badge_warn_fg,
                                palette.badge_warn_border,
                            );
                        })
                        .response
                        .on_hover_text(format!(
                            "Installed: {} ({sha_hint}) · {target_hint}/{}",
                            version::display_version(),
                            std::env::consts::ARCH
                        ));
                    });
                });
            });
    }

    fn nav_button(
        &mut self,
        ui: &mut Ui,
        palette: &ThemePalette,
        tab: Tab,
        title: &str,
        subtitle: &str,
    ) {
        let selected = self.active_tab == tab;
        let bg_idx = ui.painter().add(egui::Shape::Noop);
        let inner_resp = egui::Frame::NONE
            .corner_radius(CornerRadius::same(8))
            .inner_margin(Margin::symmetric(11, 9))
            .show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                ui.vertical(|ui| {
                    ui.spacing_mut().item_spacing.y = 2.0;
                    ui.label(RichText::new(title).size(13.5).strong().color(if selected {
                        palette.accent_soft
                    } else {
                        palette.text_primary
                    }));
                    ui.label(RichText::new(subtitle).size(10.5).color(palette.text_muted));
                });
            })
            .response;

        let rect = inner_resp.rect;
        let mut resp = inner_resp.interact(egui::Sense::click());
        let hovered = resp.hovered();
        let pressed = resp.is_pointer_button_down_on();
        let t = if self.deterministic {
            0.0
        } else {
            ui.ctx().animate_bool_with_time(resp.id, hovered, 0.14)
        };

        let (rest_fill, hover_fill, rest_border, hover_border, base_stroke) = if selected {
            (
                palette.accent_soft_bg,
                palette.accent_soft_bg.lerp_to_gamma(palette.accent, 0.18),
                palette.accent,
                palette.accent_bright,
                1.2,
            )
        } else {
            (
                palette.bg_card,
                palette.bg_hover,
                palette.border_subtle,
                palette.accent_bright,
                1.0,
            )
        };
        let fill = if pressed {
            palette.accent_soft_bg
        } else {
            rest_fill.lerp_to_gamma(hover_fill, t)
        };
        let border_col = rest_border.lerp_to_gamma(hover_border, t);
        let stroke_w = base_stroke + 0.5 * t;
        ui.painter().set(
            bg_idx,
            egui::epaint::RectShape::new(
                rect,
                CornerRadius::same(8),
                fill,
                Stroke::new(stroke_w, border_col),
                egui::StrokeKind::Inside,
            ),
        );

        if hovered {
            resp = resp.on_hover_cursor(egui::CursorIcon::PointingHand);
        }
        if resp.clicked() {
            self.active_tab = tab;
        }
    }

    fn render_library_tab(&mut self, ui: &mut Ui, palette: &ThemePalette) {
        ui.horizontal(|ui| {
            ui.vertical(|ui| {
                ui.spacing_mut().item_spacing.y = 2.0;
                ui.label(
                    RichText::new("Game Library")
                        .size(22.0)
                        .strong()
                        .color(palette.text_primary),
                );
                ui.label(
                    RichText::new(
                        "Portable .szvd virtual disks, delta overlays, and loose title directories",
                    )
                    .size(12.0)
                    .color(palette.text_muted),
                );
            });
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui
                    .add_enabled(!self.library_scanning, accent_button("Rescan", palette))
                    .clicked()
                {
                    self.rescan_library();
                }
                if ui.add(accent_button("Run D3D12 Demo", palette)).clicked() && !self.deterministic
                {
                    self.start_homebrew_demo();
                }
                if ui
                    .add(accent_button("Run 3D Temporal Demo", palette))
                    .clicked()
                    && !self.deterministic
                {
                    self.start_homebrew_3d_demo();
                }
                if !self.title_windows.is_empty() {
                    let count = self.title_windows.len();
                    let label = if count == 1 {
                        "Running in window".to_string()
                    } else {
                        format!("Running in {count} windows")
                    };
                    status_pill(ui, palette, &label, false);
                }
            });
        });

        ui.add_space(6.0);
        ui.horizontal(|ui| {
            if ui
                .add(theme::animated_button("Add Folder...", palette))
                .clicked()
            {
                self.pick_and_add_library_folder();
            }
            if ui
                .add(theme::animated_button("Add .szvd File...", palette))
                .clicked()
            {
                self.pick_and_add_szvd_file();
            }
            let missing_art_count = self
                .library_entries
                .iter()
                .filter(|e| !self.art_textures.contains_key(&e.path))
                .count();
            if ui
                .add_enabled(
                    !self.jobs.is_art_fetching() && missing_art_count > 0,
                    theme::animated_button("Fetch Missing Art", palette),
                )
                .clicked()
            {
                let targets: Vec<LibraryEntry> = self
                    .library_entries
                    .iter()
                    .filter(|e| !self.art_textures.contains_key(&e.path))
                    .cloned()
                    .collect();
                self.trigger_fetch_art_for(targets);
            }
        });

        ui.add_space(10.0);

        // Summary stats strip
        let total_count = self.library_entries.len();
        let szvd_count = self
            .library_entries
            .iter()
            .filter(|e| e.kind != EntryKind::LooseDir)
            .count();
        let loose_count = total_count.saturating_sub(szvd_count);
        let total_logical: u64 = self.library_entries.iter().map(|e| e.logical_bytes).sum();
        let total_disk: u64 = self.library_entries.iter().map(|e| e.container_bytes).sum();
        let total_saved = total_logical.saturating_sub(total_disk);
        let saved_pct = if total_logical > 0 {
            (total_saved as f64 / total_logical as f64) * 100.0
        } else {
            0.0
        };

        ui.columns(4, |cols| {
            stat_card(
                &mut cols[0],
                palette,
                "TOTAL TITLES",
                &total_count.to_string(),
                &format!("{szvd_count} .szvd · {loose_count} loose"),
                false,
            );
            stat_card(
                &mut cols[1],
                palette,
                "LOGICAL SIZE",
                &format_iec_bytes(total_logical),
                "Uncompressed footprint",
                false,
            );
            stat_card(
                &mut cols[2],
                palette,
                "ON-DISK SIZE",
                &format_iec_bytes(total_disk),
                "Actual host storage",
                false,
            );
            stat_card(
                &mut cols[3],
                palette,
                "SPACE SAVED",
                &format!("{saved_pct:.1}%"),
                &format!("{} reclaimed", format_iec_bytes(total_saved)),
                true,
            );
        });

        ui.add_space(10.0);

        // Filter + kind pills + quick path add strip
        theme::card_frame(palette)
            .inner_margin(Margin::symmetric(12, 9))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("Filter:")
                            .color(palette.text_secondary)
                            .size(12.5),
                    );
                    text_input_with_menu(
                        ui,
                        palette,
                        &mut self.search_query,
                        185.0,
                        "Search titles or paths...",
                        false,
                    );

                    ui.add_space(4.0);
                    for kind in [
                        LibraryKindFilter::All,
                        LibraryKindFilter::SzvdOnly,
                        LibraryKindFilter::LooseOnly,
                    ] {
                        let selected = self.kind_filter == kind;
                        if ui
                            .add(toggle_pill_button(kind.label(), selected, palette))
                            .clicked()
                        {
                            self.kind_filter = kind;
                        }
                    }

                    ui.add_space(6.0);
                    for (view_mode, label) in [
                        (LibraryViewMode::List, "List"),
                        (LibraryViewMode::Grid, "Grid"),
                    ] {
                        let selected = self.config.library_view == view_mode;
                        if ui
                            .add(toggle_pill_button(label, selected, palette))
                            .clicked()
                            && self.config.library_view != view_mode
                        {
                            self.config.library_view = view_mode;
                            if !self.deterministic {
                                self.persist_config();
                            }
                        }
                    }

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.add(theme::animated_button("+ Add", palette)).clicked() {
                            let trimmed = self.new_dir_input.trim();
                            if !trimmed.is_empty() {
                                let pb = PathBuf::from(trimmed);
                                let mut added = false;
                                if library::is_szvd_file(&pb) {
                                    if !self.config.library_files.contains(&pb) {
                                        self.config.library_files.push(pb);
                                        added = true;
                                    }
                                } else if !self.config.library_dirs.contains(&pb) {
                                    self.config.library_dirs.push(pb);
                                    added = true;
                                }
                                if added {
                                    self.persist_config();
                                    self.rescan_library();
                                }
                                self.new_dir_input.clear();
                            }
                        }
                        text_input_with_menu(
                            ui,
                            palette,
                            &mut self.new_dir_input,
                            165.0,
                            "Paste folder or .szvd path",
                            false,
                        );
                    });
                });
            });

        ui.add_space(8.0);

        // Live library scan progress banner
        if let Some(scan) = &self.jobs.active_scan {
            let frac = scan.fraction();
            theme::accent_card_frame(palette)
                .inner_margin(Margin::symmetric(12, 8))
                .show(ui, |ui| {
                    ui.set_min_width(ui.available_width());
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new("Scanning Library")
                                .size(12.5)
                                .strong()
                                .color(palette.text_primary),
                        );
                        let bar_w = (ui.available_width() - 260.0).max(120.0);
                        ui.add(
                            ProgressBar::new(frac)
                                .desired_width(bar_w)
                                .desired_height(12.0)
                                .fill(palette.accent)
                                .animate(!self.deterministic),
                        );
                        ui.label(
                            RichText::new(format!(
                                "{:4.0}% · {} found · {}",
                                frac * 100.0,
                                scan.progress.entries_found,
                                scan.progress.current_label
                            ))
                            .size(11.5)
                            .color(palette.text_secondary),
                        );
                    });
                });
            ui.add_space(6.0);
        }

        // Live online cover art fetch progress banner
        let mut cancel_art_fetch = false;
        if let Some(art) = &self.jobs.active_art_fetch {
            let frac = art.fraction();
            theme::accent_card_frame(palette)
                .inner_margin(Margin::symmetric(12, 8))
                .show(ui, |ui| {
                    ui.set_min_width(ui.available_width());
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(format!(
                                "Fetching art {} / {} — {}",
                                (art.done + 1).min(art.total),
                                art.total,
                                art.current_title
                            ))
                            .size(12.5)
                            .strong()
                            .color(palette.text_primary),
                        );
                        let bar_w = (ui.available_width() - 140.0).max(120.0);
                        ui.add(
                            ProgressBar::new(frac)
                                .desired_width(bar_w)
                                .desired_height(12.0)
                                .fill(palette.accent)
                                .animate(!self.deterministic),
                        );
                        ui.label(
                            RichText::new(format!("{:4.0}%", frac * 100.0))
                                .size(12.0)
                                .strong()
                                .color(palette.accent_bright),
                        );
                        if ui.add(danger_button("Cancel", palette)).clicked() {
                            cancel_art_fetch = true;
                        }
                    });
                });
            ui.add_space(6.0);
        }
        if cancel_art_fetch {
            self.jobs.cancel_art_fetch();
        }

        let mut dismiss_art_feedback = false;
        if let Some(msg) = &self.art_feedback {
            theme::card_frame(palette)
                .inner_margin(Margin::symmetric(12, 7))
                .show(ui, |ui| {
                    ui.set_min_width(ui.available_width());
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(msg).size(12.0).color(palette.text_secondary));
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui
                                .add(theme::animated_small_button("Dismiss", palette))
                                .clicked()
                            {
                                dismiss_art_feedback = true;
                            }
                        });
                    });
                });
            ui.add_space(6.0);
        }
        if dismiss_art_feedback {
            self.art_feedback = None;
        }

        if !self.scan_warnings.is_empty() {
            egui::Frame::NONE
                .fill(palette.badge_warn_bg)
                .stroke(Stroke::new(1.0, palette.badge_warn_border))
                .corner_radius(CornerRadius::same(8))
                .inner_margin(Margin::symmetric(12, 8))
                .show(ui, |ui| {
                    ui.label(
                        RichText::new(self.scan_warnings[0].as_str())
                            .size(12.0)
                            .color(palette.badge_warn_fg),
                    );
                });
            ui.add_space(6.0);
        }

        let query = self.search_query.trim().to_ascii_lowercase();
        let matching_indices: Vec<usize> = self
            .library_entries
            .iter()
            .enumerate()
            .filter(|(_, e)| {
                self.kind_filter.matches(e.kind)
                    && (query.is_empty()
                        || e.display_name.to_ascii_lowercase().contains(&query)
                        || e.path
                            .to_string_lossy()
                            .to_ascii_lowercase()
                            .contains(&query))
            })
            .map(|(i, _)| i)
            .collect();

        if matching_indices.is_empty() {
            theme::card_frame(palette).show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                ui.vertical_centered(|ui| {
                    ui.add_space(28.0);
                    ui.label(
                        RichText::new("No matching titles in configured library sources")
                            .size(15.0)
                            .strong()
                            .color(palette.text_primary),
                    );
                    ui.add_space(4.0);
                    ui.label(
                        RichText::new(
                            "Click \"Add Folder...\" or \"Add .szvd File...\", or drag-and-drop .szvd archives / folders into this window.",
                        )
                        .size(12.0)
                        .color(palette.text_muted),
                    );
                    ui.add_space(28.0);
                });
            });
            return;
        }

        let mut verify_request: Option<usize> = None;
        let mut cancel_verify_request = false;
        let mut inspect_request: Option<usize> = None;
        let mut launch_request: Option<usize> = None;
        let mut fetch_art_request: Option<usize> = None;
        let mut set_art_request: Option<usize> = None;
        let job_running = self.jobs.is_job_running();
        let art_fetching = self.jobs.is_art_fetching();

        ScrollArea::vertical()
            .auto_shrink([false, false])
            .show(ui, |ui| match self.config.library_view {
                LibraryViewMode::List => {
                    for idx in matching_indices {
                        let entry = &self.library_entries[idx];
                        let matching_verify_job = self.jobs.active_job.as_ref().filter(|job| {
                            job.finished.is_none()
                                && job.library_entry_path.as_ref() == Some(&entry.path)
                        });
                        let cover_tex = self.art_textures.get(&entry.path);

                        theme::card_frame(palette)
                            .inner_margin(Margin::symmetric(12, 10))
                            .show(ui, |ui| {
                                ui.set_min_width(ui.available_width());
                                ui.horizontal(|ui| {
                                    // Left cover art slot (88x88 crisp square tile)
                                    let (cover_rect, _) = ui.allocate_exact_size(
                                        Vec2::new(88.0, 88.0),
                                        egui::Sense::hover(),
                                    );
                                    if let Some(tex) = cover_tex {
                                        artwork::paint_cover_texture(ui, cover_rect, tex, palette);
                                    } else {
                                        artwork::paint_procedural_cover(
                                            ui, cover_rect, entry, palette,
                                        );
                                    }

                                    ui.add_space(8.0);

                                    // Right metadata + actions column
                                    ui.vertical(|ui| {
                                        ui.set_min_width(ui.available_width());

                                        // Row 1: Title + badges + primary buttons
                                        ui.horizontal(|ui| {
                                            ui.label(
                                                RichText::new(&entry.display_name)
                                                    .size(15.5)
                                                    .strong()
                                                    .color(palette.text_primary),
                                            );
                                            render_entry_kind_badge(ui, entry, palette);
                                            render_entry_verify_badge(
                                                ui,
                                                entry,
                                                matching_verify_job,
                                                palette,
                                            );

                                            ui.with_layout(
                                                egui::Layout::right_to_left(egui::Align::Center),
                                                |ui| {
                                                    if ui
                                                        .add(accent_button("Launch", palette))
                                                        .clicked()
                                                    {
                                                        launch_request = Some(idx);
                                                    }
                                                    if ui
                                                        .add(theme::animated_button(
                                                            "Inspect", palette,
                                                        ))
                                                        .clicked()
                                                    {
                                                        inspect_request = Some(idx);
                                                    }
                                                    if matching_verify_job.is_some() {
                                                        if ui
                                                            .add(danger_button("Cancel", palette))
                                                            .clicked()
                                                        {
                                                            cancel_verify_request = true;
                                                        }
                                                    } else {
                                                        let can_verify = entry.kind
                                                            != EntryKind::LooseDir
                                                            && !job_running;
                                                        if ui
                                                            .add_enabled(
                                                                can_verify,
                                                                theme::animated_button(
                                                                    "Verify", palette,
                                                                ),
                                                            )
                                                            .clicked()
                                                        {
                                                            verify_request = Some(idx);
                                                        }
                                                    }
                                                },
                                            );
                                        });

                                        ui.add_space(3.0);

                                        // Row 2: Path + file/chunk counts + overlay names
                                        ui.horizontal_wrapped(|ui| {
                                            ui.label(
                                                RichText::new(entry.path.display().to_string())
                                                    .size(11.5)
                                                    .color(palette.text_muted),
                                            );
                                            ui.label(RichText::new("·").color(palette.text_muted));
                                            let meta_summary = if entry.kind == EntryKind::LooseDir
                                            {
                                                format!(
                                                    "{} files · {} dirs",
                                                    entry.file_count, entry.dir_count
                                                )
                                            } else {
                                                format!(
                                                    "{} files · {} chunks ({} KiB)",
                                                    entry.file_count,
                                                    entry.chunk_count,
                                                    entry.chunk_size / 1024
                                                )
                                            };
                                            ui.label(
                                                RichText::new(meta_summary)
                                                    .size(11.5)
                                                    .color(palette.text_secondary),
                                            );

                                            if !entry.delta_overlays.is_empty() {
                                                ui.label(
                                                    RichText::new("·").color(palette.text_muted),
                                                );
                                                let names: Vec<String> = entry
                                                    .delta_overlays
                                                    .iter()
                                                    .filter_map(|p| {
                                                        p.file_name()
                                                            .and_then(|s| s.to_str())
                                                            .map(ToString::to_string)
                                                    })
                                                    .collect();
                                                ui.label(
                                                    RichText::new(format!(
                                                        "Overlays: {}",
                                                        names.join(", ")
                                                    ))
                                                    .size(11.5)
                                                    .color(palette.accent_bright),
                                                );
                                            }
                                        });

                                        ui.add_space(5.0);

                                        // Row 3: Live Verify Progress OR Disk Ratio + Cover Art Actions
                                        if let Some(job) = matching_verify_job {
                                            let frac = job.progress_fraction();
                                            let pct = frac * 100.0;
                                            ui.horizontal(|ui| {
                                                let bar_w =
                                                    (ui.available_width() - 335.0).max(150.0);
                                                ui.add(
                                                    ProgressBar::new(frac)
                                                        .desired_width(bar_w)
                                                        .desired_height(13.0)
                                                        .fill(palette.accent)
                                                        .animate(false),
                                                );
                                                ui.label(
                                                    RichText::new(format!("{pct:5.1}%"))
                                                        .size(12.0)
                                                        .strong()
                                                        .color(palette.accent_bright),
                                                );
                                                ui.label(
                                                    RichText::new(format!(
                                                        "{} / {} · {:.0} MB/s · ETA {}",
                                                        format_iec_bytes(job.snapshot.bytes_done),
                                                        format_iec_bytes(job.snapshot.bytes_total),
                                                        job.mb_per_sec,
                                                        job.eta_text
                                                    ))
                                                    .size(11.5)
                                                    .color(palette.text_secondary),
                                                );
                                            });
                                        } else {
                                            let ratio_on_disk = if entry.logical_bytes > 0 {
                                                (entry.container_bytes as f32
                                                    / entry.logical_bytes as f32)
                                                    .clamp(0.0, 1.0)
                                            } else {
                                                1.0
                                            };
                                            let saved = entry.space_saved_pct();
                                            ui.horizontal(|ui| {
                                                ui.add(
                                                    ProgressBar::new(ratio_on_disk)
                                                        .desired_width(185.0)
                                                        .desired_height(8.0)
                                                        .fill(if saved > 1.0 {
                                                            palette.accent
                                                        } else {
                                                            palette.text_muted
                                                        }),
                                                );
                                                ui.label(
                                                    RichText::new(format!(
                                                        "{} on disk / {} logical",
                                                        format_iec_bytes(entry.container_bytes),
                                                        format_iec_bytes(entry.logical_bytes),
                                                    ))
                                                    .size(11.5)
                                                    .color(palette.text_secondary),
                                                );
                                                if saved > 0.05 {
                                                    ui.label(
                                                        RichText::new(format!(
                                                            "({saved:.1}% saved)"
                                                        ))
                                                        .size(11.5)
                                                        .strong()
                                                        .color(palette.accent_bright),
                                                    );
                                                }
                                                ui.with_layout(
                                                    egui::Layout::right_to_left(
                                                        egui::Align::Center,
                                                    ),
                                                    |ui| {
                                                        if ui
                                                            .add(theme::animated_small_button(
                                                                "Set Art...",
                                                                palette,
                                                            ))
                                                            .clicked()
                                                        {
                                                            set_art_request = Some(idx);
                                                        }
                                                        if ui
                                                            .add_enabled(
                                                                !art_fetching,
                                                                theme::animated_small_button(
                                                                    RichText::new("Fetch Art")
                                                                        .size(11.5),
                                                                    palette,
                                                                ),
                                                            )
                                                            .clicked()
                                                        {
                                                            fetch_art_request = Some(idx);
                                                        }
                                                    },
                                                );
                                            });
                                        }
                                    });
                                });
                            });
                        ui.add_space(6.0);
                    }
                }
                LibraryViewMode::Grid => {
                    let cols = ((ui.available_width() + 10.0) / 215.0)
                        .floor()
                        .clamp(2.0, 5.0) as usize;
                    for chunk in matching_indices.chunks(cols) {
                        ui.columns(cols, |col_uis| {
                            for (col_idx, &idx) in chunk.iter().enumerate() {
                                let col_ui = &mut col_uis[col_idx];
                                let entry = &self.library_entries[idx];
                                let matching_verify_job =
                                    self.jobs.active_job.as_ref().filter(|job| {
                                        job.finished.is_none()
                                            && job.library_entry_path.as_ref() == Some(&entry.path)
                                    });
                                let cover_tex = self.art_textures.get(&entry.path);
                                let card_bg_idx = col_ui.painter().add(egui::Shape::Noop);
                                let card_resp = egui::Frame::NONE
                                    .corner_radius(CornerRadius::same(10))
                                    .inner_margin(Margin::same(10))
                                    .show(col_ui, |ui| {
                                        ui.set_min_width(ui.available_width());
                                        let poster_w = ui.available_width().max(150.0);
                                        let poster_h = (poster_w * 1.28).clamp(210.0, 250.0);
                                        let (cover_rect, _) = ui.allocate_exact_size(
                                            Vec2::new(poster_w, poster_h),
                                            egui::Sense::hover(),
                                        );
                                        if let Some(tex) = cover_tex {
                                            artwork::paint_cover_texture(
                                                ui, cover_rect, tex, palette,
                                            );
                                        } else {
                                            artwork::paint_procedural_cover(
                                                ui, cover_rect, entry, palette,
                                            );
                                        }

                                        ui.add_space(6.0);
                                        ui.label(
                                            RichText::new(&entry.display_name)
                                                .size(14.0)
                                                .strong()
                                                .color(palette.text_primary),
                                        );
                                        ui.add_space(3.0);
                                        ui.horizontal_wrapped(|ui| {
                                            render_entry_kind_badge(ui, entry, palette);
                                            render_entry_verify_badge(
                                                ui,
                                                entry,
                                                matching_verify_job,
                                                palette,
                                            );
                                        });
                                        ui.add_space(3.0);

                                        if let Some(job) = matching_verify_job {
                                            let frac = job.progress_fraction();
                                            ui.horizontal(|ui| {
                                                let bar_w = (ui.available_width() - 48.0).max(80.0);
                                                ui.add(
                                                    ProgressBar::new(frac)
                                                        .desired_width(bar_w)
                                                        .desired_height(10.0)
                                                        .fill(palette.accent)
                                                        .animate(false),
                                                );
                                                ui.label(
                                                    RichText::new(format!("{:.0}%", frac * 100.0))
                                                        .size(11.0)
                                                        .strong()
                                                        .color(palette.accent_bright),
                                                );
                                            });
                                        } else {
                                            let saved = entry.space_saved_pct();
                                            let size_line = if saved > 0.05 {
                                                format!(
                                                    "{} · {:.0}% saved",
                                                    format_iec_bytes(entry.container_bytes),
                                                    saved
                                                )
                                            } else {
                                                format_iec_bytes(entry.container_bytes)
                                            };
                                            ui.label(
                                                RichText::new(size_line)
                                                    .size(11.5)
                                                    .color(palette.text_secondary),
                                            );
                                        }

                                        ui.add_space(6.0);
                                        ui.horizontal_wrapped(|ui| {
                                            ui.spacing_mut().item_spacing.x = 5.0;
                                            if ui.add(accent_button("Launch", palette)).clicked() {
                                                launch_request = Some(idx);
                                            }
                                            if ui
                                                .add(theme::animated_button("Inspect", palette))
                                                .clicked()
                                            {
                                                inspect_request = Some(idx);
                                            }
                                            if matching_verify_job.is_some() {
                                                if ui
                                                    .add(danger_button("Cancel", palette))
                                                    .clicked()
                                                {
                                                    cancel_verify_request = true;
                                                }
                                            } else {
                                                let can_verify = entry.kind != EntryKind::LooseDir
                                                    && !job_running;
                                                if ui
                                                    .add_enabled(
                                                        can_verify,
                                                        theme::animated_button("Verify", palette),
                                                    )
                                                    .clicked()
                                                {
                                                    verify_request = Some(idx);
                                                }
                                            }
                                        });
                                        ui.add_space(3.0);
                                        ui.horizontal(|ui| {
                                            if ui
                                                .add_enabled(
                                                    !art_fetching,
                                                    theme::animated_small_button(
                                                        "Fetch Art",
                                                        palette,
                                                    ),
                                                )
                                                .clicked()
                                            {
                                                fetch_art_request = Some(idx);
                                            }
                                            if ui
                                                .add(theme::animated_small_button(
                                                    "Set Art...",
                                                    palette,
                                                ))
                                                .clicked()
                                            {
                                                set_art_request = Some(idx);
                                            }
                                        });
                                    })
                                    .response;

                                let card_hovered = col_ui.rect_contains_pointer(card_resp.rect);
                                let card_t = if self.deterministic {
                                    0.0
                                } else {
                                    col_ui.ctx().animate_bool_with_time(
                                        col_ui.make_persistent_id(("grid_card", idx)),
                                        card_hovered,
                                        0.14,
                                    )
                                };
                                let border_col =
                                    palette.border_subtle.lerp_to_gamma(palette.accent, card_t);
                                col_ui.painter().set(
                                    card_bg_idx,
                                    egui::epaint::RectShape::new(
                                        card_resp.rect,
                                        CornerRadius::same(10),
                                        palette.bg_card,
                                        Stroke::new(1.0 + 0.3 * card_t, border_col),
                                        egui::StrokeKind::Inside,
                                    ),
                                );
                            }
                        });
                        ui.add_space(8.0);
                    }
                }
            });

        if cancel_verify_request {
            self.jobs.cancel_active();
        }
        if let Some(idx) = verify_request
            && idx < self.library_entries.len()
        {
            let file_path = self.library_entries[idx].path.clone();
            let base_path = if self.library_entries[idx].kind == EntryKind::SzvdDelta {
                let parent_hash = &self.library_entries[idx].parent_root_hash_hex;
                self.library_entries
                    .iter()
                    .find(|b| b.kind == EntryKind::SzvdBase && b.root_hash_hex == *parent_hash)
                    .map(|b| b.path.clone())
            } else {
                None
            };
            let verify_target = file_path.clone();
            self.library_entries[idx].verify_status = VerifyStatus::Verifying;
            self.jobs.start_verify(
                file_path,
                base_path,
                Some(self.packer_threads),
                Some(verify_target),
            );
        }
        if let Some(idx) = inspect_request
            && let Some(entry) = self.library_entries.get(idx).cloned()
        {
            self.open_inspect_modal(entry);
        }
        if let Some(idx) = launch_request
            && let Some(entry) = self.library_entries.get(idx).cloned()
            && !self.deterministic
        {
            self.start_title_launch(entry);
        }
        if let Some(idx) = set_art_request
            && let Some(entry) = self.library_entries.get(idx).cloned()
        {
            self.pick_and_set_entry_art(ui.ctx(), &entry);
        }
        if let Some(idx) = fetch_art_request
            && let Some(entry) = self.library_entries.get(idx).cloned()
        {
            self.trigger_fetch_art_for(vec![entry]);
        }
    }

    fn render_packer_tab(&mut self, ui: &mut Ui, palette: &ThemePalette) {
        ui.vertical(|ui| {
            ui.spacing_mut().item_spacing.y = 2.0;
            ui.label(
                RichText::new(".szvd Archive & Delta Manager")
                    .size(22.0)
                    .strong()
                    .color(palette.text_primary),
            );
            ui.label(
                RichText::new(
                    "Multi-threaded seekable Zstd compression, delta overlays, and BLAKE3 Merkle verification",
                )
                .size(12.0)
                .color(palette.text_muted),
            );
        });

        ui.add_space(10.0);

        // Mode toggle strip
        ui.horizontal(|ui| {
            for mode in [PackerMode::Pack, PackerMode::Delta, PackerMode::Verify] {
                let selected = self.packer_mode == mode;
                if ui
                    .add(toggle_pill_button(mode.label(), selected, palette))
                    .clicked()
                {
                    self.packer_mode = mode;
                    self.packer_validation_err = None;
                }
            }
        });

        ui.add_space(10.0);

        let is_running = self.jobs.is_job_running();
        let det = self.deterministic;

        // Configuration card
        theme::card_frame(palette).show(ui, |ui| {
            ui.set_min_width(ui.available_width());

            let browse_dir = |buf: &mut String, title: &str| {
                if !det && let Some(dir) = rfd::FileDialog::new().set_title(title).pick_folder() {
                    *buf = dir.display().to_string();
                }
            };
            let browse_open_szvd = |buf: &mut String, title: &str| {
                if !det
                    && let Some(file) = rfd::FileDialog::new()
                        .set_title(title)
                        .add_filter("SZVD Virtual Disk", &["szvd"])
                        .pick_file()
                {
                    *buf = file.display().to_string();
                }
            };
            let browse_save_szvd = |buf: &mut String, title: &str| {
                if !det
                    && let Some(file) = rfd::FileDialog::new()
                        .set_title(title)
                        .add_filter("SZVD Virtual Disk", &["szvd"])
                        .save_file()
                {
                    *buf = file.display().to_string();
                }
            };

            match self.packer_mode {
                PackerMode::Pack => {
                    if packer_path_row(
                        ui,
                        palette,
                        "Input Folder",
                        &mut self.pack_input_dir,
                        "./dumped_title_folder",
                        "Browse...",
                    ) {
                        browse_dir(&mut self.pack_input_dir, "Select Input Title Folder");
                    }
                    if packer_path_row(
                        ui,
                        palette,
                        "Output .szvd",
                        &mut self.pack_output_szvd,
                        "./library/title.szvd",
                        "Save As...",
                    ) {
                        browse_save_szvd(&mut self.pack_output_szvd, "Save Output .szvd Archive");
                    }
                }
                PackerMode::Delta => {
                    if packer_path_row(
                        ui,
                        palette,
                        "Base .szvd",
                        &mut self.delta_base_szvd,
                        "./library/base.szvd",
                        "Browse...",
                    ) {
                        browse_open_szvd(&mut self.delta_base_szvd, "Select Base .szvd Archive");
                    }
                    if packer_path_row(
                        ui,
                        palette,
                        "Updated Folder",
                        &mut self.delta_updated_dir,
                        "./updated_title_folder",
                        "Browse...",
                    ) {
                        browse_dir(&mut self.delta_updated_dir, "Select Updated Title Folder");
                    }
                    if packer_path_row(
                        ui,
                        palette,
                        "Output Delta .szvd",
                        &mut self.delta_output_szvd,
                        "./library/update_delta.szvd",
                        "Save As...",
                    ) {
                        browse_save_szvd(&mut self.delta_output_szvd, "Save Delta .szvd Overlay");
                    }
                }
                PackerMode::Verify => {
                    if packer_path_row(
                        ui,
                        palette,
                        "Target .szvd",
                        &mut self.verify_target_szvd,
                        "./library/title.szvd",
                        "Browse...",
                    ) {
                        browse_open_szvd(&mut self.verify_target_szvd, "Select .szvd to Verify");
                    }
                    if packer_path_row(
                        ui,
                        palette,
                        "Base .szvd (optional)",
                        &mut self.verify_base_szvd,
                        "Required only when verifying a delta overlay",
                        "Browse...",
                    ) {
                        browse_open_szvd(&mut self.verify_base_szvd, "Select Base .szvd for Delta");
                    }
                }
            }

            ui.add_space(10.0);

            if self.packer_mode != PackerMode::Verify {
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new("Chunk Size:").color(palette.text_secondary));
                    for kib in [64u32, 128, 256] {
                        let active = self.packer_chunk_kib == kib;
                        if ui
                            .add_enabled(
                                self.packer_mode == PackerMode::Pack,
                                toggle_pill_button(&format!("{kib} KiB"), active, palette),
                            )
                            .clicked()
                        {
                            self.packer_chunk_kib = kib;
                        }
                    }

                    ui.add_space(14.0);
                    ui.label(RichText::new("Zstd Level:").color(palette.text_secondary));
                    for (label, lvl) in [("Fast 1", 1), ("Balanced 3", 3), ("Compact 6", 6)] {
                        let active = self.packer_zstd_level == lvl;
                        if ui.add(toggle_pill_button(label, active, palette)).clicked() {
                            self.packer_zstd_level = lvl;
                        }
                    }
                    ui.add(egui::Slider::new(&mut self.packer_zstd_level, 1..=19));
                });

                ui.add_space(6.0);
            }

            ui.horizontal(|ui| {
                ui.label(RichText::new("Worker Threads:").color(palette.text_secondary));
                ui.add(
                    egui::DragValue::new(&mut self.packer_threads)
                        .range(1..=nyxia_vfs::MAX_THREADS)
                        .speed(0.25),
                );
                ui.add_space(14.0);
                if self.packer_mode != PackerMode::Verify {
                    ui.checkbox(&mut self.packer_align_4k, "4 KiB Align Physical Chunks")
                        .on_hover_cursor(egui::CursorIcon::PointingHand);
                }

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui
                        .add_enabled(is_running, danger_button("Cancel", palette))
                        .clicked()
                    {
                        self.jobs.cancel_active();
                    }

                    let start_label = match self.packer_mode {
                        PackerMode::Pack => "Start Pack",
                        PackerMode::Delta => "Create Delta",
                        PackerMode::Verify => "Start Verify",
                    };
                    if ui
                        .add_enabled(!is_running, accent_button(start_label, palette))
                        .clicked()
                    {
                        self.start_packer_job();
                    }
                });
            });

            if let Some(err) = &self.packer_validation_err {
                ui.add_space(6.0);
                ui.label(RichText::new(err).size(12.0).color(palette.danger));
            }
        });

        ui.add_space(12.0);

        // Live progress card
        if let Some(job) = &self.jobs.active_job {
            render_job_progress_card(ui, palette, job);
        } else {
            theme::card_frame(palette).show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                ui.label(
                    RichText::new("No active operation")
                        .size(14.0)
                        .strong()
                        .color(palette.text_primary),
                );
                ui.label(
                    RichText::new(
                        "Choose an input folder and output .szvd above, then click Start Pack to stream, deduplicate, and compress chunks with live MB/s and ETA.",
                    )
                    .size(12.0)
                    .color(palette.text_muted),
                );
            });
        }
    }

    fn start_packer_job(&mut self) {
        self.packer_validation_err = None;
        let mut opts = match SzvdOptions::default().with_chunk_kib(self.packer_chunk_kib) {
            Ok(o) => o,
            Err(e) => {
                self.packer_validation_err = Some(e.to_string());
                return;
            }
        };
        opts.zstd_level = self.packer_zstd_level.clamp(1, 19);
        opts.align_4k = self.packer_align_4k;
        opts.threads = Some(self.packer_threads.clamp(1, nyxia_vfs::MAX_THREADS));

        match self.packer_mode {
            PackerMode::Pack => {
                let input = self.pack_input_dir.trim();
                let output = self.pack_output_szvd.trim();
                if input.is_empty() || output.is_empty() {
                    self.packer_validation_err =
                        Some("Provide both Input Folder and Output .szvd path.".to_string());
                    return;
                }
                self.jobs
                    .start_pack(PathBuf::from(input), PathBuf::from(output), opts);
            }
            PackerMode::Delta => {
                let base = self.delta_base_szvd.trim();
                let updated = self.delta_updated_dir.trim();
                let output = self.delta_output_szvd.trim();
                if base.is_empty() || updated.is_empty() || output.is_empty() {
                    self.packer_validation_err = Some(
                        "Provide Base .szvd, Updated Folder, and Output Delta .szvd.".to_string(),
                    );
                    return;
                }
                self.jobs.start_delta(
                    PathBuf::from(base),
                    PathBuf::from(updated),
                    PathBuf::from(output),
                    opts,
                );
            }
            PackerMode::Verify => {
                let target = self.verify_target_szvd.trim();
                if target.is_empty() {
                    self.packer_validation_err =
                        Some("Provide a Target .szvd path to verify.".to_string());
                    return;
                }
                let base = self.verify_base_szvd.trim();
                let base_opt = (!base.is_empty()).then(|| PathBuf::from(base));
                self.jobs.start_verify(
                    PathBuf::from(target),
                    base_opt,
                    Some(self.packer_threads.clamp(1, nyxia_vfs::MAX_THREADS)),
                    None,
                );
            }
        }
    }

    fn render_settings_tab(&mut self, ui: &mut Ui, palette: &ThemePalette) {
        ui.vertical(|ui| {
            ui.spacing_mut().item_spacing.y = 2.0;
            ui.label(
                RichText::new("System & Settings")
                    .size(22.0)
                    .strong()
                    .color(palette.text_primary),
            );
            ui.label(
                RichText::new(
                    "Appearance themes, cover artwork, portable zero-installer config, and Gantry Vulkan 1.3 GPU hardware",
                )
                .size(12.0)
                .color(palette.text_muted),
            );
        });

        ui.add_space(4.0);

        ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            // Card 1: Appearance / Dark & Light Themes + Cover Art
            theme::card_frame(palette)
                .inner_margin(Margin::symmetric(13, 8))
                .show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("Appearance & Color Theme")
                            .size(15.0)
                            .strong()
                            .color(palette.text_primary),
                    );
                    theme::pill_badge(
                        ui,
                        self.config.theme.label(),
                        palette.accent_soft_bg,
                        palette.accent_soft,
                        palette.border,
                    );
                });
                ui.add_space(6.0);

                let mut chosen_theme = None;
                ui.columns(4, |cols| {
                    for (i, theme_id) in ThemeId::ALL[0..4].iter().enumerate() {
                        let active = self.config.theme == *theme_id;
                        if cols[i]
                            .add(theme_swatch_button(*theme_id, active, palette))
                            .clicked()
                        {
                            chosen_theme = Some(*theme_id);
                        }
                    }
                });
                ui.add_space(4.0);
                ui.columns(4, |cols| {
                    for (i, theme_id) in ThemeId::ALL[4..8].iter().enumerate() {
                        let active = self.config.theme == *theme_id;
                        if cols[i]
                            .add(theme_swatch_button(*theme_id, active, palette))
                            .clicked()
                        {
                            chosen_theme = Some(*theme_id);
                        }
                    }
                });
                if let Some(new_theme) = chosen_theme {
                    self.set_theme(ui.ctx(), new_theme);
                }

                ui.add_space(8.0);
                ui.separator();
                ui.add_space(6.0);

                // Cover Art configuration inside same compact card
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        RichText::new("Cover Art:")
                            .size(13.0)
                            .strong()
                            .color(palette.text_primary),
                    );
                    if ui
                        .checkbox(&mut self.config.allow_online_art, "Allow online cover art fetch")
                        .on_hover_cursor(egui::CursorIcon::PointingHand)
                        .changed()
                        && !self.deterministic
                    {
                        self.persist_config();
                    }
                    ui.add_space(10.0);
                    ui.label(
                        RichText::new("SteamGridDB API Key:")
                            .size(12.0)
                            .color(palette.text_secondary),
                    );
                    let resp = text_input_with_menu(
                        ui,
                        palette,
                        &mut self.config.steamgriddb_api_key,
                        185.0,
                        "Optional (Steam fallback used if blank)",
                        !self.show_sgdb_key,
                    );
                    if resp.lost_focus() && !self.deterministic {
                        self.persist_config();
                    }
                    if ui
                        .add(theme::animated_button(
                            if self.show_sgdb_key { "Hide" } else { "Show" },
                            palette,
                        ))
                        .clicked()
                    {
                        self.show_sgdb_key = !self.show_sgdb_key;
                    }
                    if ui
                        .add(theme::animated_button("Clear Cache", palette))
                        .clicked()
                        && !self.deterministic
                    {
                        match artwork::clear_art_cache(&self.art_cache_dir) {
                            Ok(n) => {
                                self.art_textures.clear();
                                self.art_feedback = Some(format!("Cleared {n} cached cover(s)."));
                            }
                            Err(err) => {
                                self.art_feedback = Some(format!("Clear failed: {err}"));
                            }
                        }
                    }
                });
            });

            ui.add_space(5.0);

            // Card 2: Portable config & Library folders/files
            theme::card_frame(palette)
                .inner_margin(Margin::symmetric(13, 8))
                .show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("Portable Configuration")
                            .size(15.0)
                            .strong()
                            .color(palette.text_primary),
                    );
                    let is_fallback = matches!(
                        self.config_status,
                        ConfigStorageStatus::InMemoryFallback { .. }
                    );
                    theme::pill_badge(
                        ui,
                        self.config_status.summary_label(),
                        if is_fallback {
                            palette.badge_warn_bg
                        } else {
                            palette.accent_soft_bg
                        },
                        if is_fallback {
                            palette.badge_warn_fg
                        } else {
                            palette.accent_soft
                        },
                        if is_fallback {
                            palette.badge_warn_border
                        } else {
                            palette.border
                        },
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.add(accent_button("Save Config", palette)).clicked() {
                            self.config.default_chunk_kib = self.packer_chunk_kib;
                            self.config.default_zstd_level = self.packer_zstd_level;
                            self.config.default_threads = self.packer_threads;
                            self.config.align_4k = self.packer_align_4k;
                            self.persist_config();
                        }
                        if ui
                            .add(theme::animated_button("Reset Defaults", palette))
                            .clicked()
                        {
                            self.config = NyxiaConfig::default();
                            self.packer_chunk_kib = self.config.default_chunk_kib;
                            self.packer_zstd_level = self.config.default_zstd_level;
                            self.packer_threads = default_thread_count();
                            self.packer_align_4k = self.config.align_4k;
                            self.applied_theme = None;
                            self.ensure_theme_applied(ui.ctx());
                            self.persist_config();
                            self.rescan_library();
                        }
                    });
                });

                ui.add_space(2.0);
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        RichText::new(format!(
                            "Config file: {} (schema v{})",
                            self.config_status.path().display(),
                            self.config.version
                        ))
                        .size(11.5)
                        .color(palette.text_secondary),
                    );
                    if let Some(feedback) = &self.config_feedback {
                        ui.label(RichText::new("·").color(palette.text_muted));
                        let (msg, color) = match feedback {
                            Ok(s) => (s.as_str(), palette.accent_bright),
                            Err(e) => (e.as_str(), palette.badge_warn_fg),
                        };
                        ui.label(RichText::new(msg).size(11.5).color(color));
                    }
                });

                ui.add_space(4.0);
                ui.label(
                    RichText::new("Library Folders & Standalone .szvd Files")
                        .size(12.5)
                        .strong()
                        .color(palette.text_primary),
                );

                let mut remove_dir_idx: Option<usize> = None;
                for (i, dir) in self.config.library_dirs.iter().enumerate() {
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(format!("[DIR] {}", dir.display()))
                                .size(12.0)
                                .color(palette.text_secondary),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui
                                .add(theme::animated_danger_button("Remove", palette).small())
                                .clicked()
                            {
                                remove_dir_idx = Some(i);
                            }
                        });
                    });
                }
                if let Some(idx) = remove_dir_idx {
                    self.config.library_dirs.remove(idx);
                    self.persist_config();
                    self.rescan_library();
                }

                let mut remove_file_idx: Option<usize> = None;
                for (i, file) in self.config.library_files.iter().enumerate() {
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(format!("[.SZVD] {}", file.display()))
                                .size(12.0)
                                .color(palette.text_secondary),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui
                                .add(theme::animated_danger_button("Remove", palette).small())
                                .clicked()
                            {
                                remove_file_idx = Some(i);
                            }
                        });
                    });
                }
                if let Some(idx) = remove_file_idx {
                    self.config.library_files.remove(idx);
                    self.persist_config();
                    self.rescan_library();
                }

                ui.horizontal(|ui| {
                    text_input_with_menu(
                        ui,
                        palette,
                        &mut self.new_dir_input,
                        320.0,
                        "Enter library folder or .szvd path...",
                        false,
                    );
                    if ui
                        .add(theme::animated_button("+ Add Path", palette))
                        .clicked()
                    {
                        let trimmed = self.new_dir_input.trim();
                        if !trimmed.is_empty() {
                            let pb = PathBuf::from(trimmed);
                            let mut changed = false;
                            if library::is_szvd_file(&pb) {
                                if !self.config.library_files.contains(&pb) {
                                    self.config.library_files.push(pb);
                                    changed = true;
                                }
                            } else if !self.config.library_dirs.contains(&pb) {
                                self.config.library_dirs.push(pb);
                                changed = true;
                            }
                            if changed {
                                self.persist_config();
                                self.rescan_library();
                            }
                            self.new_dir_input.clear();
                        }
                    }
                    if ui
                        .add(theme::animated_button("Browse Folder...", palette))
                        .clicked()
                    {
                        self.pick_and_add_library_folder();
                    }
                    if ui
                        .add(theme::animated_button("Add .szvd File...", palette))
                        .clicked()
                    {
                        self.pick_and_add_szvd_file();
                    }
                    if ui
                        .add(theme::animated_button("Rescan", palette))
                        .clicked()
                    {
                        self.rescan_library();
                    }
                });
            });

            ui.add_space(5.0);

            // Card 3: Gantry Vulkan 1.3 GPU & Validation Self-Test
            theme::card_frame(palette)
                .inner_margin(Margin::symmetric(13, 8))
                .show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("Gantry Vulkan 1.3 GPU & Validation Self-Test")
                            .size(15.0)
                            .strong()
                            .color(palette.text_primary),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .add_enabled(
                                !self.smoke_running,
                                accent_button(
                                    if self.smoke_running {
                                        "Running Smoke Test..."
                                    } else {
                                        "Run Vulkan Validation Smoke Test"
                                    },
                                    palette,
                                ),
                            )
                            .clicked()
                            && !self.deterministic
                        {
                            self.smoke_running = true;
                            self.jobs
                                .start_smoke_async(Some(self.config.selected_device), true);
                        }

                        if ui
                            .add_enabled(
                                !self.devices_probing,
                                theme::animated_button("Refresh GPUs", palette),
                            )
                            .clicked()
                            && !self.deterministic
                        {
                            self.devices_probing = true;
                            self.jobs.probe_devices_async();
                        }
                    });
                });

                if self.smoke_running || self.devices_probing {
                    ui.add_space(6.0);
                    let status_txt = if self.smoke_running {
                        "Running Gantry Vulkan 1.3 compute shader & validation self-test..."
                    } else {
                        "Probing Vulkan 1.3 physical devices via Gantry VkHost..."
                    };
                    ui.horizontal(|ui| {
                        ui.add(
                            ProgressBar::new(0.65)
                                .desired_width(220.0)
                                .desired_height(10.0)
                                .fill(palette.accent)
                                .animate(!self.deterministic),
                        );
                        ui.label(
                            RichText::new(status_txt)
                                .size(11.5)
                                .color(palette.text_secondary),
                        );
                    });
                }

                ui.add_space(6.0);

                if self.devices.is_empty() {
                    ui.label(
                        RichText::new(if self.devices_probing {
                            "Probing Vulkan 1.3 physical devices via Gantry VkHost..."
                        } else {
                            "No Vulkan 1.3 adapters detected on this host."
                        })
                        .size(12.0)
                        .color(palette.text_muted),
                    );
                } else {
                    let mut select_device: Option<usize> = None;
                    for dev in &self.devices {
                        let selected = self.config.selected_device == dev.index;
                        let frame = if selected {
                            theme::accent_card_frame(palette)
                        } else {
                            theme::card_frame(palette)
                        };
                        frame.inner_margin(Margin::symmetric(12, 9)).show(ui, |ui| {
                            ui.set_min_width(ui.available_width());
                            ui.horizontal(|ui| {
                                theme::pill_badge(
                                    ui,
                                    &format!("GPU {}", dev.index),
                                    palette.accent_soft_bg,
                                    palette.accent_soft,
                                    palette.border,
                                );
                                ui.label(
                                    RichText::new(&dev.name)
                                        .size(13.5)
                                        .strong()
                                        .color(palette.text_primary),
                                );
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        if selected {
                                            theme::pill_badge(
                                                ui,
                                                "SELECTED",
                                                palette.accent_soft_bg,
                                                palette.accent_bright,
                                                palette.accent,
                                            );
                                        } else if ui
                                            .add(theme::animated_button("Select", palette))
                                            .clicked()
                                        {
                                            select_device = Some(dev.index);
                                        }
                                    },
                                );
                            });
                            ui.add_space(3.0);
                            ui.horizontal_wrapped(|ui| {
                                let mem_label = if dev.memory_budget_mib > 0 {
                                    format!("{} MiB VRAM budget", dev.memory_budget_mib)
                                } else if dev.unified_memory {
                                    "Unified memory".to_string()
                                } else {
                                    "Device-local memory".to_string()
                                };
                                ui.label(
                                    RichText::new(format!(
                                        "Vulkan {}.{} · PCI {:04x}:{:04x} · {} · Timeline Fences: {} · Dynamic Rendering: {}",
                                        dev.api_version.0,
                                        dev.api_version.1,
                                        dev.vendor_id,
                                        dev.device_id,
                                        mem_label,
                                        if dev.timeline_fences { "yes" } else { "no" },
                                        if dev.dynamic_rendering { "yes" } else { "no" },
                                    ))
                                    .size(11.5)
                                    .color(palette.text_secondary),
                                );
                            });
                        });
                        ui.add_space(6.0);
                    }
                    if let Some(dev_idx) = select_device {
                        self.config.selected_device = dev_idx;
                        self.persist_config();
                    }
                }

                if let Some(res) = &self.smoke_status {
                    ui.add_space(4.0);
                    match res {
                        Ok(report) => {
                            egui::Frame::NONE
                                .fill(palette.accent_soft_bg)
                                .stroke(Stroke::new(1.0, palette.accent))
                                .corner_radius(CornerRadius::same(8))
                                .inner_margin(Margin::symmetric(12, 9))
                                .show(ui, |ui| {
                                    ui.set_min_width(ui.available_width());
                                    ui.horizontal_wrapped(|ui| {
                                        theme::pill_badge(
                                            ui,
                                            "SMOKE PASS",
                                            palette.bg_canvas,
                                            palette.accent_bright,
                                            palette.accent,
                                        );
                                        ui.label(
                                            RichText::new(format!(
                                                "{} · {} compute lanes · {} SPIR-V words · {} validation errors · {:.2} ms",
                                                report.adapter_name,
                                                report.lanes,
                                                report.spirv_words,
                                                report.validation_errors,
                                                report.elapsed_ms
                                            ))
                                            .size(12.0)
                                            .color(palette.text_primary),
                                        );
                                    });
                                });
                        }
                        Err(err) => {
                            egui::Frame::NONE
                                .fill(palette.badge_err_bg)
                                .stroke(Stroke::new(1.0, palette.danger))
                                .corner_radius(CornerRadius::same(8))
                                .inner_margin(Margin::symmetric(12, 9))
                                .show(ui, |ui| {
                                    ui.set_min_width(ui.available_width());
                                    ui.label(
                                        RichText::new(format!("Vulkan Smoke Failed: {err}"))
                                            .size(12.0)
                                            .color(palette.danger),
                                    );
                                });
                        }
                    }
                }
            });

            ui.add_space(5.0);

            // Card 4: Upscaling & Frame Generation (FidelityFX SDK 2.x)
            theme::card_frame(palette)
                .inner_margin(Margin::symmetric(13, 8))
                .show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                let selected_dev = self
                    .devices
                    .get(self.config.selected_device)
                    .or_else(|| self.devices.first());
                let active_adapter = selected_dev
                    .map(|d| d.name.as_str())
                    .unwrap_or("Vulkan 1.3 Adapter");
                let (_, fsr4_badge) = if self.deterministic {
                    Fsr4Tier::classify(active_adapter)
                } else if let Some(dev) = selected_dev {
                    Fsr4Tier::classify_with_pci(&dev.name, dev.vendor_id, dev.device_id)
                } else {
                    Fsr4Tier::classify(active_adapter)
                };

                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        RichText::new("Upscaling & Frame Generation (FidelityFX)")
                            .size(15.0)
                            .strong()
                            .color(palette.text_primary),
                    );
                    theme::pill_badge(
                        ui,
                        &fsr4_badge,
                        palette.accent_soft_bg,
                        palette.accent_soft,
                        palette.border,
                    );
                    let (sdk_ok, sdk_label) = if self.deterministic {
                        (self.ffx_probe.is_available(), self.ffx_probe.summary())
                    } else {
                        (
                            self.ffx_probe.api_2x_ready(),
                            self.ffx_probe.live_ffi_summary(),
                        )
                    };
                    theme::pill_badge(
                        ui,
                        &sdk_label,
                        if sdk_ok {
                            palette.badge_ok_bg
                        } else {
                            palette.badge_warn_bg
                        },
                        if sdk_ok {
                            palette.badge_ok_fg
                        } else {
                            palette.badge_warn_fg
                        },
                        palette.border,
                    );
                    if !self.deterministic {
                        let mode_label = self.ffx_probe.runtime_mode().label();
                        let versions = self.ffx_probe.sdk_versions();
                        if !versions.is_empty() {
                            theme::pill_badge(
                                ui,
                                &format!("{mode_label} · {}", versions.join(", ")),
                                palette.accent_soft_bg,
                                palette.accent_soft,
                                palette.border,
                            );
                        }
                    }
                });
                ui.add_space(6.0);

                // Backend selector
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        RichText::new("Backend:")
                            .size(12.5)
                            .strong()
                            .color(palette.text_secondary),
                    );
                    for backend in UpscalerBackend::ALL {
                        let selected = self.config.upscaler_backend == backend;
                        let btn = if selected {
                            accent_button(backend.label(), palette)
                        } else {
                            theme::animated_button(backend.label(), palette)
                        };
                        if ui.add(btn).clicked() && !self.deterministic {
                            self.config.upscaler_backend = backend;
                            self.persist_config();
                        }
                    }
                });

                ui.add_space(4.0);

                // Quality preset selector
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        RichText::new("Quality:")
                            .size(12.5)
                            .strong()
                            .color(palette.text_secondary),
                    );
                    for quality in UpscalerQuality::ALL {
                        let selected = self.config.upscaler_quality == quality;
                        let btn = if selected {
                            accent_button(quality.label(), palette)
                        } else {
                            theme::animated_button(quality.label(), palette)
                        };
                        if ui.add(btn).clicked() && !self.deterministic {
                            self.config.upscaler_quality = quality;
                            self.persist_config();
                        }
                    }
                });

                ui.add_space(4.0);

                // Sharpness + Frame Gen + Frame Cap Pacing
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        RichText::new("Sharpness:")
                            .size(12.5)
                            .color(palette.text_secondary),
                    );
                    if ui
                        .add(
                            egui::Slider::new(&mut self.config.upscaler_sharpness, 0.0..=1.0)
                                .fixed_decimals(2),
                        )
                        .changed()
                        && !self.deterministic
                    {
                        self.persist_config();
                    }
                    ui.add_space(8.0);
                    if ui
                        .checkbox(
                            &mut self.config.frame_gen_enabled,
                            "FSR 3.1.5 Optical Flow / Frame Gen",
                        )
                        .on_hover_cursor(egui::CursorIcon::PointingHand)
                        .changed()
                        && !self.deterministic
                    {
                        self.persist_config();
                    }
                });

                ui.add_space(4.0);

                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        RichText::new("Frame Pacing:")
                            .size(12.5)
                            .strong()
                            .color(palette.text_secondary),
                    );
                    for cap in FrameCapMode::ALL {
                        let selected = self.config.frame_cap_mode == cap;
                        let btn = if selected {
                            accent_button(cap.label(), palette)
                        } else {
                            theme::animated_button(cap.label(), palette)
                        };
                        if ui.add(btn).clicked() && !self.deterministic {
                            self.config.frame_cap_mode = cap;
                            for win in &self.title_windows {
                                win.session.set_frame_cap(cap);
                            }
                            self.persist_config();
                        }
                    }
                });
            });

            ui.add_space(5.0);
            self.render_shader_cache_card(ui, palette);

            ui.add_space(5.0);
            self.render_version_updates_card(ui, palette);
        });
    }

    fn effective_gui_cache_paths(&self) -> (Option<PathBuf>, Option<PathBuf>) {
        crate::pipeline_cache::resolve_gui_cache_paths(
            self.config.shader_cache_enabled,
            self.pipeline_cache_path.clone(),
            self.shader_cache_path.clone(),
        )
    }

    fn refresh_shader_cache_snapshot(&mut self) {
        let (pc, sc) = self.effective_gui_cache_paths();
        self.shader_cache_snapshot =
            crate::pipeline_cache::inspect_disk_caches(pc.as_deref(), sc.as_deref());
    }

    fn render_shader_cache_card(&mut self, ui: &mut Ui, palette: &ThemePalette) {
        let session_active = !self.title_windows.is_empty();
        theme::card_frame(palette)
            .inner_margin(Margin::symmetric(13, 8))
            .show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("Shader & Pipeline Cache")
                            .size(15.0)
                            .strong()
                            .color(palette.text_primary),
                    );
                    let badge_text = if self.config.shader_cache_enabled {
                        "ENABLED"
                    } else {
                        "DISABLED"
                    };
                    theme::pill_badge(
                        ui,
                        badge_text,
                        if self.config.shader_cache_enabled {
                            palette.accent_soft_bg
                        } else {
                            palette.badge_warn_bg
                        },
                        if self.config.shader_cache_enabled {
                            palette.accent_soft
                        } else {
                            palette.badge_warn_fg
                        },
                        if self.config.shader_cache_enabled {
                            palette.border
                        } else {
                            palette.badge_warn_border
                        },
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let clear_btn = ui.add_enabled(
                            !session_active,
                            theme::animated_button("Clear Shader Cache", palette),
                        );
                        let clear_btn = if session_active {
                            clear_btn.on_disabled_hover_text(
                                "Stop active guest sessions before clearing shader cache.",
                            )
                        } else {
                            clear_btn
                        };
                        if clear_btn.clicked() && !self.deterministic {
                            let (pc, sc) = crate::pipeline_cache::resolve_gui_cache_paths(
                                true,
                                self.pipeline_cache_path.clone(),
                                self.shader_cache_path.clone(),
                            );
                            match crate::pipeline_cache::clear_disk_caches(
                                pc.as_deref(),
                                sc.as_deref(),
                            ) {
                                Ok((files, bytes)) => {
                                    self.shader_cache_feedback = Some(format!(
                                        "Cleared shader cache ({files} file(s), {}).",
                                        crate::pipeline_cache::format_bytes_human(bytes)
                                    ));
                                }
                                Err(err) => {
                                    self.shader_cache_feedback =
                                        Some(format!("Clear failed: {err}"));
                                }
                            }
                            self.refresh_shader_cache_snapshot();
                        }
                    });
                });

                ui.add_space(4.0);
                let mut enabled = self.config.shader_cache_enabled;
                if ui
                    .checkbox(
                        &mut enabled,
                        RichText::new("Persist compiled SPIR-V shaders & Vulkan pipeline cache")
                            .size(12.5)
                            .color(palette.text_secondary),
                    )
                    .changed()
                    && !self.deterministic
                {
                    self.config.shader_cache_enabled = enabled;
                    self.persist_config();
                    self.refresh_shader_cache_snapshot();
                }

                let snap = &self.shader_cache_snapshot;
                ui.add_space(2.0);
                if let Some(pc_path) = &snap.pipeline_path {
                    ui.label(
                        RichText::new(format!(
                            "Vulkan Pipeline Cache: {} ({})",
                            pc_path.display(),
                            crate::pipeline_cache::format_bytes_human(snap.pipeline_bytes)
                        ))
                        .size(11.5)
                        .color(palette.text_muted),
                    );
                } else {
                    ui.label(
                        RichText::new("Vulkan Pipeline Cache: inactive")
                            .size(11.5)
                            .color(palette.text_muted),
                    );
                }
                if let Some(sc_path) = &snap.shader_path {
                    let entries_note = match (snap.shader_entries, snap.shader_matches_build) {
                        (Some(count), Some(true)) => format!(", {count} entries"),
                        (Some(count), Some(false)) => {
                            format!(", {count} entries (stale build fingerprint)")
                        }
                        _ => String::new(),
                    };
                    ui.label(
                        RichText::new(format!(
                            "SPIR-V Shader Cache: {} ({}{entries_note})",
                            sc_path.display(),
                            crate::pipeline_cache::format_bytes_human(snap.shader_bytes)
                        ))
                        .size(11.5)
                        .color(palette.text_muted),
                    );
                } else {
                    ui.label(
                        RichText::new("SPIR-V Shader Cache: inactive")
                            .size(11.5)
                            .color(palette.text_muted),
                    );
                }

                if let Some(msg) = &self.shader_cache_feedback {
                    ui.add_space(2.0);
                    ui.label(RichText::new(msg).size(11.5).color(palette.accent_soft));
                }
            });
    }

    fn render_update_banner(&mut self, ui: &mut Ui, palette: &ThemePalette) {
        if self.deterministic {
            return;
        }
        let Some(Ok(UpdateCheckOutcome::UpdateAvailable(info))) = self.update_status.clone() else {
            return;
        };
        if self.config.dismissed_update_tag.as_deref() == Some(info.tag_name.as_str()) {
            return;
        }

        let installing = self.jobs.active_update_install.clone();
        let can_install =
            info.asset_download_url.is_some() && info.checksums_download_url.is_some();

        egui::Frame::NONE
            .fill(palette.accent_soft_bg)
            .stroke(Stroke::new(1.0, palette.border))
            .corner_radius(CornerRadius::same(8))
            .inner_margin(Margin::symmetric(12, 8))
            .show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        RichText::new(format!(
                            "Update available: {} (installed {})",
                            info.tag_name,
                            version::display_version()
                        ))
                        .size(12.5)
                        .strong()
                        .color(palette.accent_bright),
                    );
                    if info.prerelease {
                        theme::pill_badge(
                            ui,
                            "PRE-RELEASE",
                            palette.badge_warn_bg,
                            palette.badge_warn_fg,
                            palette.badge_warn_border,
                        );
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .add_enabled(
                                installing.is_none(),
                                theme::animated_button("Dismiss", palette),
                            )
                            .clicked()
                        {
                            self.config.dismissed_update_tag = Some(info.tag_name.clone());
                            self.persist_config();
                        }
                        if can_install
                            && ui
                                .add_enabled(
                                    installing.is_none(),
                                    accent_button(
                                        if installing.is_some() {
                                            "Updating..."
                                        } else {
                                            "Update & Relaunch"
                                        },
                                        palette,
                                    ),
                                )
                                .clicked()
                        {
                            self.update_action_err = None;
                            self.jobs.install_update_async(info.clone());
                        }
                        if ui
                            .add(theme::animated_button("View Release & Changelog", palette))
                            .clicked()
                        {
                            self.update_action_err = open_external_https_url(&info.html_url).err();
                        }
                    });
                });
                if let Some(active) = &installing {
                    ui.add_space(5.0);
                    ui.horizontal(|ui| {
                        ui.add(
                            ProgressBar::new(active.progress.fraction())
                                .desired_width(220.0)
                                .desired_height(6.0),
                        );
                        ui.label(
                            RichText::new(&active.progress.status_text)
                                .size(11.5)
                                .color(palette.text_secondary),
                        );
                    });
                }
                if let Some(err) = &self.update_action_err {
                    ui.add_space(3.0);
                    ui.label(RichText::new(err).size(11.5).color(palette.danger));
                }
            });
        ui.add_space(8.0);
    }

    fn render_version_updates_card(&mut self, ui: &mut Ui, palette: &ThemePalette) {
        theme::card_frame(palette)
            .inner_margin(Margin::symmetric(13, 8))
            .show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        RichText::new("Version & Updates")
                            .size(15.0)
                            .strong()
                            .color(palette.text_primary),
                    );
                    let (badge_label, badge_bg, badge_fg, badge_border) = if self.update_checking {
                        (
                            "Checking...".to_string(),
                            palette.accent_soft_bg,
                            palette.accent_soft,
                            palette.border,
                        )
                    } else {
                        match &self.update_status {
                            Some(Ok(UpdateCheckOutcome::UpToDate { .. })) => (
                                "Up to date".to_string(),
                                palette.accent_soft_bg,
                                palette.accent_soft,
                                palette.border,
                            ),
                            Some(Ok(UpdateCheckOutcome::UpdateAvailable(info))) => (
                                format!("Update available: {}", info.tag_name),
                                palette.badge_warn_bg,
                                palette.badge_warn_fg,
                                palette.badge_warn_border,
                            ),
                            Some(Err(_)) => (
                                "Check failed".to_string(),
                                palette.badge_err_bg,
                                palette.danger,
                                palette.danger,
                            ),
                            None => (
                                "Not checked".to_string(),
                                palette.bg_card_elevated,
                                palette.text_muted,
                                palette.border_subtle,
                            ),
                        }
                    };
                    theme::pill_badge(ui, &badge_label, badge_bg, badge_fg, badge_border);
                });

                ui.add_space(4.0);
                let commit_sha = if self.deterministic {
                    "showcase"
                } else {
                    version::GIT_SHA
                };
                let target_label = if self.deterministic {
                    "portable/x86_64".to_string()
                } else {
                    format!("{}/{}", std::env::consts::OS, std::env::consts::ARCH)
                };
                ui.label(
                    RichText::new(format!(
                        "Installed: {} · Commit: {commit_sha} · Target: {target_label}",
                        version::display_version()
                    ))
                    .size(12.0)
                    .color(palette.text_secondary),
                );

                ui.add_space(6.0);
                let available_info = match &self.update_status {
                    Some(Ok(UpdateCheckOutcome::UpdateAvailable(info))) => Some(info.clone()),
                    _ => None,
                };
                let installing = self.jobs.active_update_install.clone();
                ui.horizontal_wrapped(|ui| {
                    let check_btn = ui.add_enabled(
                        !self.update_checking && installing.is_none(),
                        accent_button(
                            if self.update_checking {
                                "Checking for Updates..."
                            } else {
                                "Check for Updates Now"
                            },
                            palette,
                        ),
                    );
                    if check_btn.clicked()
                        && !self.deterministic
                        && !self.update_checking
                        && installing.is_none()
                    {
                        self.update_checking = true;
                        self.update_action_err = None;
                        self.jobs.check_updates_async(self.config.include_prereleases);
                    }

                    if ui
                        .add(theme::animated_button("Open Releases Page", palette))
                        .clicked()
                        && !self.deterministic
                    {
                        self.update_action_err =
                            open_external_https_url(updater::RELEASES_PAGE_URL).err();
                    }

                    if let Some(info) = &available_info {
                        if ui
                            .add(theme::animated_button(
                                "View Release & Changelog",
                                palette,
                            ))
                            .clicked()
                            && !self.deterministic
                        {
                            self.update_action_err =
                                open_external_https_url(&info.html_url).err();
                        }
                        if info.asset_download_url.is_some()
                            && info.checksums_download_url.is_some()
                            && ui
                                .add_enabled(
                                    installing.is_none(),
                                    accent_button(
                                        if installing.is_some() {
                                            "Updating..."
                                        } else {
                                            "Update & Relaunch"
                                        },
                                        palette,
                                    ),
                                )
                                .clicked()
                            && !self.deterministic
                        {
                            self.update_action_err = None;
                            self.jobs.install_update_async(info.clone());
                        }
                    }
                });

                if let Some(active) = &installing {
                    ui.add_space(5.0);
                    ui.horizontal(|ui| {
                        ui.add(
                            ProgressBar::new(active.progress.fraction())
                                .desired_width(240.0)
                                .desired_height(6.0),
                        );
                        ui.label(
                            RichText::new(&active.progress.status_text)
                                .size(11.5)
                                .color(palette.text_secondary),
                        );
                    });
                } else if self.update_checking {
                    ui.add_space(4.0);
                    let t = ui.ctx().input(|i| i.time) as f32;
                    let pulse = 0.25 + 0.55 * (0.5 + 0.5 * (t * 3.0).sin());
                    ui.add(
                        ProgressBar::new(pulse)
                            .desired_width(220.0)
                            .desired_height(6.0),
                    );
                }

                if let Some(Err(err)) = &self.update_status {
                    ui.add_space(4.0);
                    ui.label(RichText::new(err).size(11.5).color(palette.danger));
                }
                if let Some(err) = &self.update_action_err {
                    ui.add_space(3.0);
                    ui.label(RichText::new(err).size(11.5).color(palette.danger));
                }

                ui.add_space(6.0);
                ui.horizontal_wrapped(|ui| {
                    if ui
                        .checkbox(
                            &mut self.config.check_updates_on_startup,
                            "Check for updates automatically on startup",
                        )
                        .on_hover_cursor(egui::CursorIcon::PointingHand)
                        .changed()
                        && !self.deterministic
                    {
                        self.persist_config();
                    }
                    ui.add_space(10.0);
                    if ui
                        .checkbox(
                            &mut self.config.include_prereleases,
                            "Include pre-release builds (alpha / beta)",
                        )
                        .on_hover_cursor(egui::CursorIcon::PointingHand)
                        .changed()
                        && !self.deterministic
                    {
                        self.persist_config();
                    }
                });

                if let Some(dismissed) = self.config.dismissed_update_tag.clone() {
                    ui.add_space(4.0);
                    ui.horizontal_wrapped(|ui| {
                        ui.label(
                            RichText::new(format!("Dismissed reminder: {dismissed}"))
                                .size(11.5)
                                .color(palette.text_muted),
                        );
                        if ui
                            .add(theme::animated_button("Show Reminder Again", palette))
                            .clicked()
                            && !self.deterministic
                        {
                            self.config.dismissed_update_tag = None;
                            self.persist_config();
                        }
                    });
                }

                ui.add_space(4.0);
                ui.label(
                    RichText::new(
                        "Portable releases ship with SHA256SUMS.txt and SLSA Build Level 3 attestations.",
                    )
                    .size(11.0)
                    .color(palette.text_muted),
                );
            });
    }

    fn render_modals(&mut self, ctx: &egui::Context, palette: &ThemePalette) {
        let mut close_inspect = false;
        let mut nav_target: Option<String> = None;
        let mut modal_set_art: Option<LibraryEntry> = None;
        let mut modal_fetch_art: Option<LibraryEntry> = None;

        if let Some(entry) = self.inspect_entry.clone() {
            let cover_tex = self.art_textures.get(&entry.path);
            Window::new(format!("Inspect — {}", entry.display_name))
                .collapsible(false)
                .resizable(false)
                .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
                .fixed_size(Vec2::new(620.0, 0.0))
                .show(ctx, |ui| {
                    ui.horizontal(|ui| {
                        let (cover_rect, _) =
                            ui.allocate_exact_size(Vec2::new(72.0, 96.0), egui::Sense::hover());
                        if let Some(tex) = cover_tex {
                            artwork::paint_cover_texture(ui, cover_rect, tex, palette);
                        } else {
                            artwork::paint_procedural_cover(ui, cover_rect, &entry, palette);
                        }
                        ui.add_space(8.0);
                        ui.vertical(|ui| {
                            ui.label(
                                RichText::new(entry.path.display().to_string())
                                    .size(11.5)
                                    .color(palette.text_muted),
                            );
                            ui.add_space(6.0);
                            egui::Grid::new("inspect_grid")
                                .num_columns(2)
                                .spacing([16.0, 4.0])
                                .show(ui, |ui| {
                                    ui.label("Kind");
                                    ui.label(entry.kind.badge_label());
                                    ui.end_row();
                                    ui.label("Logical / On-Disk");
                                    ui.label(format!(
                                        "{} / {} ({:.1}% saved)",
                                        format_iec_bytes(entry.logical_bytes),
                                        format_iec_bytes(entry.container_bytes),
                                        entry.space_saved_pct()
                                    ));
                                    ui.end_row();
                                    ui.label("Files / Dirs");
                                    ui.label(format!(
                                        "{} files / {} dirs",
                                        entry.file_count, entry.dir_count
                                    ));
                                    ui.end_row();
                                    ui.label("Chunks (Z/R/0/P)");
                                    ui.label(format!(
                                        "{} ({} / {} / {} / {})",
                                        entry.chunk_count,
                                        entry.zstd_chunks,
                                        entry.raw_chunks,
                                        entry.zero_chunks,
                                        entry.parent_ref_chunks
                                    ));
                                    ui.end_row();
                                    ui.label("BLAKE3 Root");
                                    ui.label(
                                        RichText::new(&entry.root_hash_hex)
                                            .size(10.5)
                                            .color(palette.accent_bright),
                                    );
                                    ui.end_row();
                                });
                        });
                    });

                    ui.add_space(8.0);
                    ui.separator();
                    ui.add_space(6.0);

                    // Interactive Virtual File Browser (TitleVfs::read_dir)
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new("Virtual File Browser")
                                .size(13.0)
                                .strong()
                                .color(palette.text_primary),
                        );
                        let crumb = if self.inspect_vfs_path.is_empty() {
                            "/".to_string()
                        } else {
                            format!("/{}", self.inspect_vfs_path)
                        };
                        ui.label(RichText::new(crumb).size(12.0).color(palette.accent_bright));
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if !self.inspect_vfs_path.is_empty()
                                && ui
                                    .add(theme::animated_small_button("Up (..)", palette))
                                    .clicked()
                            {
                                let parent = self
                                    .inspect_vfs_path
                                    .rsplit_once('/')
                                    .map_or(String::new(), |(p, _)| p.to_string());
                                nav_target = Some(parent);
                            }
                        });
                    });

                    ui.add_space(4.0);
                    theme::card_frame(palette)
                        .inner_margin(Margin::same(8))
                        .show(ui, |ui| {
                            ui.set_min_width(ui.available_width());
                            if let Some(err) = &self.inspect_vfs_err {
                                ui.label(
                                    RichText::new(format!("Cannot browse archive: {err}"))
                                        .size(12.0)
                                        .color(palette.danger),
                                );
                            } else if self.inspect_vfs_entries.is_empty() {
                                ui.label(
                                    RichText::new("(Empty directory)")
                                        .size(12.0)
                                        .color(palette.text_muted),
                                );
                            } else {
                                ScrollArea::vertical()
                                    .id_salt("inspect_vfs_scroll")
                                    .max_height(180.0)
                                    .auto_shrink([false, false])
                                    .show(ui, |ui| {
                                        for item in &self.inspect_vfs_entries {
                                            ui.horizontal(|ui| {
                                                if item.kind == VfsNodeKind::Directory {
                                                    if ui
                                                        .add(
                                                            AnimatedButton::new(
                                                                format!("[DIR] {}", item.name),
                                                                ButtonVariant::Custom {
                                                                    fill: palette.bg_card_elevated,
                                                                    hover_fill: palette.bg_hover,
                                                                    active_fill: palette
                                                                        .accent_soft_bg,
                                                                    text: palette.accent_bright,
                                                                    hover_text: palette.accent_soft,
                                                                    border: palette.border_subtle,
                                                                    hover_border: palette
                                                                        .accent_bright,
                                                                    base_stroke: 1.0,
                                                                },
                                                                palette,
                                                            )
                                                            .small(),
                                                        )
                                                        .clicked()
                                                    {
                                                        nav_target = Some(item.path.clone());
                                                    }
                                                } else {
                                                    ui.label(
                                                        RichText::new(&item.name)
                                                            .size(12.0)
                                                            .color(palette.text_primary),
                                                    );
                                                }
                                                ui.with_layout(
                                                    egui::Layout::right_to_left(
                                                        egui::Align::Center,
                                                    ),
                                                    |ui| {
                                                        let size_label = if item.kind
                                                            == VfsNodeKind::Directory
                                                        {
                                                            "DIR".to_string()
                                                        } else {
                                                            format_iec_bytes(item.size)
                                                        };
                                                        ui.label(
                                                            RichText::new(size_label)
                                                                .size(11.5)
                                                                .color(palette.text_muted),
                                                        );
                                                    },
                                                );
                                            });
                                        }
                                    });
                            }
                        });

                    ui.add_space(10.0);
                    ui.horizontal(|ui| {
                        if ui
                            .add(theme::animated_button("Set Art...", palette))
                            .clicked()
                        {
                            modal_set_art = Some(entry.clone());
                        }
                        if ui
                            .add_enabled(
                                !self.jobs.is_art_fetching(),
                                theme::animated_button("Fetch Online Art", palette),
                            )
                            .clicked()
                        {
                            modal_fetch_art = Some(entry.clone());
                        }
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.add(theme::animated_button("Close", palette)).clicked() {
                                close_inspect = true;
                            }
                        });
                    });
                });
        }
        if let Some(new_path) = nav_target {
            self.navigate_inspect_vfs(new_path);
        }
        if let Some(entry) = modal_set_art {
            self.pick_and_set_entry_art(ctx, &entry);
        }
        if let Some(entry) = modal_fetch_art {
            self.trigger_fetch_art_for(vec![entry]);
        }
        if close_inspect {
            self.inspect_entry = None;
            self.inspect_vfs = None;
        }

        self.show_launch_viewport(ctx, palette);
    }

    fn alloc_session_id(&mut self) -> u64 {
        let id = self.next_session_id;
        self.next_session_id = self.next_session_id.saturating_add(1);
        id
    }

    fn start_homebrew_demo(&mut self) {
        let title = "Nyxia D3D12 Homebrew Demo";
        if self
            .title_windows
            .iter()
            .any(|w| w.session.title_name == title)
        {
            return;
        }
        let id = self.alloc_session_id();
        let session = LaunchSession::start_homebrew_demo(
            Some(self.config.selected_device),
            true,
            self.config.frame_cap_mode,
            self.pipeline_cache_path.clone(),
            self.shader_cache_path.clone(),
            self.config.shader_cache_enabled,
        );
        self.title_windows
            .push(TitleWindowSession::new(id, session));
    }

    fn start_homebrew_3d_demo(&mut self) {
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
        self.title_windows
            .push(TitleWindowSession::new(id, session));
    }

    fn start_bench(&mut self) {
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
        let session = LaunchSession::start_bench(Some(self.config.selected_device), true, settings);
        self.title_windows
            .push(TitleWindowSession::new(id, session));
    }

    fn start_title_launch(&mut self, entry: LibraryEntry) {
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
        let id = self.alloc_session_id();
        let session = LaunchSession::start_title(
            entry.display_name,
            entry.path,
            Some(self.config.selected_device),
            true,
            self.config.frame_cap_mode,
            self.pipeline_cache_path.clone(),
            self.shader_cache_path.clone(),
            self.config.shader_cache_enabled,
        );
        self.title_windows
            .push(TitleWindowSession::new(id, session));
    }

    fn show_launch_viewport(&mut self, ctx: &egui::Context, palette: &ThemePalette) {
        if self.title_windows.is_empty() {
            return;
        }

        let icon = Arc::new(artwork::build_nx_window_icon(palette));
        let selected_device = self.config.selected_device;
        let upscaler_backend = self.config.upscaler_backend;
        let upscaler_quality = self.config.upscaler_quality;
        let mut frame_cap_mode = self.config.frame_cap_mode;
        let mut pending_frame_cap: Option<FrameCapMode> = None;
        let mut to_remove: Vec<usize> = Vec::new();
        let hw_slots = if self.deterministic {
            [GamepadState::default(); MAX_GAMEPAD_SLOTS]
        } else {
            self.gamepad_poller.poll_slots()
        };
        let single_window = self.title_windows.len() == 1;
        let hw_connected_count = hw_slots.iter().filter(|s| s.connected).count();
        let first_hw_slot = hw_slots.iter().position(|s| s.connected);
        let input_badge_label = if hw_connected_count == 1 {
            format!("Gamepad {}", first_hw_slot.unwrap_or(0) + 1)
        } else if hw_connected_count > 1 {
            format!("{hw_connected_count} Gamepads")
        } else {
            "Keyboard".to_string()
        };

        for (idx, win) in self.title_windows.iter_mut().enumerate() {
            let mut close_requested = false;
            let mut stop_clicked = false;
            let vp_title = format!("Nyxia — {}", win.session.title_name);
            let builder = ViewportBuilder::default()
                .with_title(vp_title)
                .with_inner_size([860.0, 760.0])
                .with_min_inner_size([560.0, 480.0])
                .with_icon(Arc::clone(&icon));

            ctx.show_viewport_immediate(win.viewport_id, builder, |vp_ctx, _class| {
                theme::apply_nyxia_theme(vp_ctx, palette, false);
                if frame_cap_mode == FrameCapMode::Uncapped {
                    vp_ctx.request_repaint();
                } else {
                    vp_ctx.request_repaint_after(Duration::from_millis(8));
                }

                if vp_ctx.input(|i| i.viewport().close_requested()) {
                    close_requested = true;
                }

                // Poll background Hardware Report runner if active
                if let Some(rx) = &win.bench_report_rx
                    && let Ok(res) = rx.try_recv()
                {
                    win.bench_report_running = false;
                    win.bench_report_rx = None;
                    if let Some(paused) = &win.session.bench_paused {
                        paused.store(false, Ordering::Release);
                    }
                    match res {
                        Ok(report) => {
                            let md = report.to_markdown();
                            let copied = arboard::Clipboard::new()
                                .and_then(|mut cb| cb.set_text(md.clone()))
                                .is_ok();
                            vp_ctx.copy_text(md);
                            win.bench_report = Some(report);
                            win.bench_report_status = Some(Ok(if copied {
                                "Hardware report copied to clipboard!".to_string()
                            } else {
                                "Hardware report generated (click Copy if clipboard blocked)"
                                    .to_string()
                            }));
                        }
                        Err(err) => {
                            win.bench_report_status = Some(Err(err));
                        }
                    }
                }

                // Physical XInput + Keyboard -> VirtualInput gamepad forwarding & Esc to stop
                let mut kb_buttons: u32 = 0;
                let mut direct_page: Option<BenchPage> = None;
                let vp_focused = vp_ctx.input(|i| i.focused);
                if vp_focused {
                    vp_ctx.input(|i| {
                        if i.key_pressed(egui::Key::Escape) {
                            stop_clicked = true;
                        }
                        if i.key_pressed(egui::Key::Q) {
                            kb_buttons |= 0x0100; // LB
                        }
                        if i.key_pressed(egui::Key::E) {
                            kb_buttons |= 0x0200; // RB
                        }
                        if i.key_pressed(egui::Key::Num1) {
                            direct_page = Some(BenchPage::Compute);
                        } else if i.key_pressed(egui::Key::Num2) {
                            direct_page = Some(BenchPage::Raster3d);
                        } else if i.key_pressed(egui::Key::Num3) {
                            direct_page = Some(BenchPage::Textures);
                        } else if i.key_pressed(egui::Key::Num4) {
                            direct_page = Some(BenchPage::Temporal);
                        } else if i.key_pressed(egui::Key::Num5) {
                            direct_page = Some(BenchPage::Io);
                        } else if i.key_pressed(egui::Key::Num6) {
                            direct_page = Some(BenchPage::BvhRt);
                        } else if i.key_pressed(egui::Key::Num7) {
                            direct_page = Some(BenchPage::DxilSm6);
                        } else if i.key_pressed(egui::Key::Num8) {
                            direct_page = Some(BenchPage::Fsr4Fg);
                        } else if i.key_pressed(egui::Key::Num9) {
                            direct_page = Some(BenchPage::XboxGdk);
                        } else if i.key_pressed(egui::Key::Num0) {
                            direct_page = Some(BenchPage::DxilSm66);
                        }
                        if i.key_down(egui::Key::ArrowUp) || i.key_down(egui::Key::W) {
                            kb_buttons |= 0x0001;
                        }
                        if i.key_down(egui::Key::ArrowDown) || i.key_down(egui::Key::S) {
                            kb_buttons |= 0x0002;
                        }
                        if i.key_down(egui::Key::ArrowLeft) || i.key_down(egui::Key::A) {
                            kb_buttons |= 0x0004;
                        }
                        if i.key_down(egui::Key::ArrowRight) || i.key_down(egui::Key::D) {
                            kb_buttons |= 0x0008;
                        }
                        if i.key_down(egui::Key::Space) {
                            kb_buttons |= 0x1000; // A
                        }
                        if i.key_down(egui::Key::Enter) {
                            kb_buttons |= 0x0010; // Start
                        }
                    });
                }

                if single_window || vp_focused {
                    let kb_state = GamepadState {
                        connected: true,
                        buttons: kb_buttons,
                        ..Default::default()
                    };
                    let merged_slot0 = merge_gamepad_with_keyboard(hw_slots[0], kb_state);
                    let newly_pressed = merged_slot0.buttons & !win.prev_gamepad_buttons;
                    win.prev_gamepad_buttons = merged_slot0.buttons;

                    if let Some(bench_cfg) = &win.session.bench_settings {
                        let mut cfg = bench_cfg.lock().unwrap_or_else(|e| e.into_inner());
                        if let Some(p) = direct_page {
                            cfg.active_page = p;
                        } else if newly_pressed & 0x0100 != 0 {
                            cfg.active_page = cfg.active_page.prev();
                        } else if newly_pressed & 0x0200 != 0 {
                            cfg.active_page = cfg.active_page.next();
                        }
                    }

                    if let Some(input) = win.session.input() {
                        let _ = input.set_gamepad_state(0, merged_slot0);
                        for (slot_idx, gp) in hw_slots.iter().enumerate().skip(1) {
                            let _ = input.set_gamepad_state(slot_idx as u8, *gp);
                        }
                    }
                } else {
                    // Sync with current hardware buttons so a held LB/RB doesn't trigger
                    // a spurious rising edge when this window regains focus.
                    win.prev_gamepad_buttons = hw_slots[0].buttons;
                    if let Some(input) = win.session.input() {
                        for slot_idx in 0..MAX_GAMEPAD_SLOTS {
                            let _ = input.set_gamepad_state(slot_idx as u8, GamepadState::default());
                        }
                    }
                }

                // Upload newest PresentedFrame into this window's TextureHandle
                let latest = win.session.frame_sink.latest_frame();
                if let Some(frame) = &latest
                    && win.last_frame_index != Some(frame.frame_index)
                {
                    let now = Instant::now();
                    if let (Some(prev_time), Some(prev_idx)) =
                        (win.last_frame_instant, win.last_frame_index)
                    {
                        let dt = now.duration_since(prev_time).as_secs_f32();
                        let delta_frames = frame.frame_index.saturating_sub(prev_idx).max(1) as f32;
                        if dt > 0.0001 {
                            let inst_fps = delta_frames / dt;
                            win.fps_ema = if win.fps_ema == 0.0 {
                                inst_fps
                            } else {
                                win.fps_ema * 0.85 + inst_fps * 0.15
                            };
                        }
                    }
                    win.last_frame_instant = Some(now);
                    win.last_frame_index = Some(frame.frame_index);

                    let img = ColorImage::from_rgba_unmultiplied(
                        [frame.width as usize, frame.height as usize],
                        &frame.rgba8,
                    );
                    match &mut win.texture {
                        Some(tex) => tex.set(img, TextureOptions::NEAREST),
                        None => {
                            win.texture = Some(vp_ctx.load_texture(
                                format!("nyxia-title-viewport-{}", win.session_id),
                                img,
                                TextureOptions::NEAREST,
                            ));
                        }
                    }
                }

                let runtime_state = win
                    .session
                    .state
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .clone();
                let frame_count = win.session.frame_sink.frame_count();
                let val_errs = win.session.validation_errors.load(Ordering::Acquire);
                let logs_snapshot = win
                    .session
                    .logs
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .clone();

                egui::Panel::top(format!("nyxia_vp_top_{}", win.session_id))
                    .frame(
                        egui::Frame::NONE
                            .fill(palette.bg_sidebar)
                            .inner_margin(Margin::symmetric(12, 8))
                            .stroke(Stroke::new(1.0, palette.border_subtle)),
                    )
                    .show(vp_ctx, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            let adapter_label = match &runtime_state {
                                RuntimeState::Running { adapter_name } => adapter_name.as_str(),
                                RuntimeState::Starting => "Starting...",
                                RuntimeState::Diagnostics(_) => "PE32+ Diagnostics",
                                RuntimeState::Failed(_) => "Failed",
                                RuntimeState::Stopped => "Stopped",
                            };
                            status_pill(ui, palette, adapter_label, false);

                            if let Some(f) = &latest {
                                status_pill(ui, palette, &format!("{}x{}", f.width, f.height), false);
                            }
                            if let Some(d3d_cfg) = &win.session.demo3d_settings {
                                let cfg =
                                    d3d_cfg.lock().unwrap_or_else(|p| p.into_inner()).clone();
                                let [rw, rh] = if cfg.backend == UpscalerBackend::Off {
                                    [DEMO_WIDTH, DEMO_HEIGHT]
                                } else {
                                    cfg.quality.render_size([DEMO_WIDTH, DEMO_HEIGHT])
                                };
                                status_pill(
                                    ui,
                                    palette,
                                    &format!(
                                        "{rw}x{rh} -> {DEMO_WIDTH}x{DEMO_HEIGHT} · {}",
                                        cfg.backend.label()
                                    ),
                                    false,
                                );
                            }
                            if let Some(bench_cfg) = &win.session.bench_settings {
                                let cfg =
                                    bench_cfg.lock().unwrap_or_else(|p| p.into_inner()).clone();
                                status_pill(
                                    ui,
                                    palette,
                                    &format!(
                                        "{} · Workload {}",
                                        cfg.active_page.title(),
                                        cfg.workload_level
                                    ),
                                    false,
                                );
                            }
                            status_pill(ui, palette, &format!("Frames: {frame_count}"), false);
                            status_pill(ui, palette, &format!("FPS: {:.1}", win.fps_ema), false);
                            if hw_connected_count > 0 {
                                status_pill(ui, palette, &input_badge_label, false);
                            } else {
                                theme::pill_badge(
                                    ui,
                                    &input_badge_label,
                                    palette.bg_card_elevated,
                                    palette.text_secondary,
                                    palette.border_subtle,
                                );
                            }

                            for cap in FrameCapMode::ALL {
                                let active = frame_cap_mode == cap;
                                let btn = if active {
                                    accent_button(cap.label(), palette).small()
                                } else {
                                    theme::animated_button(cap.label(), palette).small()
                                };
                                if ui.add(btn).clicked() {
                                    win.session.set_frame_cap(cap);
                                    frame_cap_mode = cap;
                                    pending_frame_cap = Some(cap);
                                }
                            }

                            if win.session.has_audio() {
                                let muted = win.session.is_audio_muted();
                                let audio_label = if muted { "Audio Muted" } else { "Audio On" };
                                let audio_btn = if muted {
                                    theme::animated_button(audio_label, palette).small()
                                } else {
                                    accent_button(audio_label, palette).small()
                                };
                                if ui.add(audio_btn).clicked() {
                                    win.session.set_audio_muted(!muted);
                                }
                            }

                            status_pill(
                                ui,
                                palette,
                                &format!("{val_errs} val err"),
                                val_errs > 0,
                            );

                            if ui.add(danger_button("Stop", palette).small()).clicked() {
                                stop_clicked = true;
                            }
                            let log_label = if win.show_runtime_logs {
                                "Hide Logs"
                            } else {
                                "HLE Logs"
                            };
                            if ui
                                .add(theme::animated_button(log_label, palette).small())
                                .clicked()
                            {
                                win.show_runtime_logs = !win.show_runtime_logs;
                            }
                        });

                        if let Some(bench_cfg) = &win.session.bench_settings {
                            ui.add_space(6.0);
                            let mut active_page = bench_cfg
                                .lock()
                                .unwrap_or_else(|p| p.into_inner())
                                .active_page;
                            let mut run_all_clicked = false;
                            ui.horizontal_wrapped(|ui| {
                                for page in BenchPage::ALL {
                                    let active = active_page == page;
                                    let btn = if active {
                                        accent_button(page.short_label(), palette).small()
                                    } else {
                                        theme::animated_button(page.short_label(), palette).small()
                                    };
                                    if ui.add(btn).clicked() {
                                        active_page = page;
                                        bench_cfg
                                            .lock()
                                            .unwrap_or_else(|p| p.into_inner())
                                            .active_page = page;
                                    }
                                }
                                let run_label = if win.bench_report_running {
                                    "Running All 10..."
                                } else {
                                    "Run All 10 & Copy Hardware Report"
                                };
                                if ui
                                    .add_enabled(
                                        !win.bench_report_running,
                                        accent_button(run_label, palette).small(),
                                    )
                                    .clicked()
                                {
                                    run_all_clicked = true;
                                }
                                if ui
                                    .add(
                                        AnimatedButton::new(
                                            "Open Hardware Issue",
                                            ButtonVariant::Standard,
                                            palette,
                                        )
                                        .small(),
                                    )
                                    .clicked()
                                {
                                    let url = "https://github.com/jdominick05/nyxia/issues/new?template=hardware_report.yml";
                                    win.open_issue_status = Some(
                                        open_external_https_url(url)
                                            .map(|()| "Opened hardware issue form in browser.".to_string()),
                                    );
                                }
                            });
                            if run_all_clicked {
                                win.bench_report_running = true;
                                win.bench_report_status = None;
                                if let Some(paused) = &win.session.bench_paused {
                                    paused.store(true, Ordering::Release);
                                }
                                let (tx, rx) = std::sync::mpsc::channel();
                                win.bench_report_rx = Some(rx);
                                let dev = Some(selected_device);
                                let workload = bench_cfg
                                    .lock()
                                    .unwrap_or_else(|p| p.into_inner())
                                    .workload_level;
                                std::thread::spawn(move || {
                                    let res = crate::bench::run_bench_suite(
                                        &BenchPage::ALL,
                                        100,
                                        None,
                                        dev,
                                        true,
                                        None,
                                        upscaler_backend,
                                        upscaler_quality,
                                        workload,
                                    )
                                    .map_err(|e| format!("{e:#}"));
                                    let _ = tx.send(res);
                                });
                            }
                        }
                    });

                egui::Panel::bottom(format!("nyxia_vp_bottom_{}", win.session_id))
                    .frame(
                        egui::Frame::NONE
                            .fill(palette.bg_sidebar)
                            .inner_margin(Margin::symmetric(12, 8))
                            .stroke(Stroke::new(1.0, palette.border_subtle)),
                    )
                    .show(vp_ctx, |ui| {
                        ui.label(
                            RichText::new(
                                "Controls: Arrow Keys / WASD = D-Pad · Space = A · Enter = Start · 1-9, 0 / Q / E = Bench Page · Esc = Stop",
                            )
                            .size(11.0)
                            .color(palette.text_muted),
                        );

                        let has_extra = win.bench_report_status.is_some()
                            || win.open_issue_status.is_some()
                            || win.bench_report.is_some()
                            || win.show_runtime_logs;
                        if has_extra {
                            ui.add_space(6.0);
                            ScrollArea::vertical()
                                .id_salt(("nyxia_vp_bottom_scroll", win.session_id))
                                .max_height(210.0)
                                .show(ui, |ui| {
                                    if let Some(status) = &win.bench_report_status {
                                        let (msg, color) = match status {
                                            Ok(m) => (m.as_str(), palette.badge_ok_fg),
                                            Err(e) => (e.as_str(), palette.badge_warn_fg),
                                        };
                                        ui.label(RichText::new(msg).size(11.5).color(color));
                                    }
                                    if let Some(issue_status) = &win.open_issue_status {
                                        let (msg, color) = match issue_status {
                                            Ok(m) => (m.as_str(), palette.badge_ok_fg),
                                            Err(e) => (e.as_str(), palette.badge_warn_fg),
                                        };
                                        ui.label(RichText::new(msg).size(11.5).color(color));
                                    }
                                    if let Some(report) = &win.bench_report {
                                        ui.add_space(4.0);
                                        theme::card_frame(palette).show(ui, |ui| {
                                            ui.label(
                                                RichText::new(format!(
                                                    "Hardware Report — {} ({} / {})",
                                                    report.adapter_name, report.os, report.arch
                                                ))
                                                .size(12.0)
                                                .strong()
                                                .color(palette.text_primary),
                                            );
                                            let val_color = if report.validation_active {
                                                palette.badge_ok_fg
                                            } else if report.validation_requested {
                                                palette.badge_warn_fg
                                            } else {
                                                palette.text_muted
                                            };
                                            ui.label(
                                                RichText::new(format!(
                                                    "Validation: {}",
                                                    report.validation_status_label()
                                                ))
                                                .size(11.0)
                                                .color(val_color),
                                            );
                                            ui.add_space(4.0);
                                            egui::Grid::new((
                                                "bench_report_grid",
                                                win.session_id,
                                            ))
                                            .striped(true)
                                            .spacing([12.0, 3.0])
                                            .show(ui, |ui| {
                                                for hdr in [
                                                    "Page",
                                                    "Status",
                                                    "Frames",
                                                    "Median ms",
                                                    "P95 ms",
                                                    "FPS",
                                                    "Val Err",
                                                    "BLAKE3",
                                                ] {
                                                    ui.label(
                                                        RichText::new(hdr)
                                                            .size(11.0)
                                                            .strong()
                                                            .color(palette.text_muted),
                                                    );
                                                }
                                                ui.end_row();
                                                for p in &report.pages {
                                                    ui.label(RichText::new(&p.page).size(11.0));
                                                    ui.label(
                                                        RichText::new(&p.status).size(11.0).color(
                                                            if p.status == "PASS" {
                                                                palette.badge_ok_fg
                                                            } else {
                                                                palette.badge_warn_fg
                                                            },
                                                        ),
                                                    );
                                                    ui.label(
                                                        RichText::new(p.frames.to_string())
                                                            .size(11.0),
                                                    );
                                                    ui.label(
                                                        RichText::new(format!(
                                                            "{:.2}",
                                                            p.median_frame_ms
                                                        ))
                                                        .size(11.0),
                                                    );
                                                    ui.label(
                                                        RichText::new(format!(
                                                            "{:.2}",
                                                            p.p95_frame_ms
                                                        ))
                                                        .size(11.0),
                                                    );
                                                    ui.label(
                                                        RichText::new(format!(
                                                            "{:.1}",
                                                            p.uncapped_fps
                                                        ))
                                                        .size(11.0),
                                                    );
                                                    let val_err_txt = if report.validation_active {
                                                        p.validation_errors.to_string()
                                                    } else {
                                                        "N/A".to_string()
                                                    };
                                                    ui.label(
                                                        RichText::new(val_err_txt).size(11.0),
                                                    );
                                                    let short_h = &p.readback_blake3
                                                        [..p.readback_blake3.len().min(12)];
                                                    ui.label(RichText::new(short_h).size(11.0));
                                                    ui.end_row();
                                                }
                                            });
                                        });
                                    }
                                    if win.show_runtime_logs {
                                        ui.add_space(4.0);
                                        theme::card_frame(palette).show(ui, |ui| {
                                            for line in &logs_snapshot {
                                                ui.label(
                                                    RichText::new(line)
                                                        .size(11.0)
                                                        .color(palette.text_secondary),
                                                );
                                            }
                                        });
                                    }
                                });
                        }
                    });

                egui::CentralPanel::default()
                    .frame(
                        egui::Frame::NONE
                            .fill(Color32::from_rgb(8, 11, 15))
                            .inner_margin(Margin::same(10)),
                    )
                    .show(vp_ctx, |ui| match &runtime_state {
                        RuntimeState::Diagnostics(diag) => {
                            theme::card_frame(palette).show(ui, |ui| {
                                ui.label(
                                    RichText::new("Unsupported / Unresolved Guest Imports")
                                        .size(14.0)
                                        .strong()
                                        .color(palette.badge_warn_fg),
                                );
                                ui.add_space(4.0);
                                ui.label(
                                    RichText::new(format!(
                                        "Executable: {} | Entry RVA: 0x{:08X} | ImageBase: 0x{:016X}",
                                        diag.executable_path,
                                        diag.entry_point_rva,
                                        diag.image_base
                                    ))
                                    .size(11.5)
                                    .color(palette.text_secondary),
                                );
                                ui.label(
                                    RichText::new(format!(
                                        "Sections: {} | Imported DLLs: {} | Unresolved APIs: {}",
                                        diag.sections.len(),
                                        diag.imported_dlls.len(),
                                        diag.unresolved.len()
                                    ))
                                    .size(11.5)
                                    .color(palette.text_secondary),
                                );
                                ui.add_space(6.0);
                                ScrollArea::vertical().show(ui, |ui| {
                                    for (dll, sym) in &diag.unresolved {
                                        ui.label(
                                            RichText::new(format!("• {dll} ! {sym}"))
                                                .size(11.5)
                                                .color(palette.text_primary),
                                        );
                                    }
                                });
                            });
                        }
                        RuntimeState::Failed(err) => {
                            theme::card_frame(palette).show(ui, |ui| {
                                ui.label(
                                    RichText::new("Guest Runtime Error")
                                        .size(14.0)
                                        .strong()
                                        .color(palette.badge_warn_fg),
                                );
                                ui.add_space(4.0);
                                ui.label(
                                    RichText::new(err)
                                        .size(12.0)
                                        .color(palette.text_secondary),
                                );
                            });
                        }
                        _ => {
                            let avail = ui.available_size();
                            ui.centered_and_justified(|ui| {
                                if let Some(tex) = &win.texture {
                                    let size = tex.resolution_vec2();
                                    let scale = (avail.x / size.x.max(1.0))
                                        .min(avail.y / size.y.max(1.0))
                                        .max(0.1);
                                    ui.add(Image::new((tex.id(), size * scale)));
                                } else {
                                    ui.label(
                                        RichText::new("Booting PE32+ guest & Gantry VkHost...")
                                            .size(14.0)
                                            .color(palette.text_secondary),
                                    );
                                }
                            });
                        }
                    });
            });

            if stop_clicked || close_requested {
                win.session.stop();
                to_remove.push(idx);
            }
        }

        let removed_any = !to_remove.is_empty();
        for idx in to_remove.into_iter().rev() {
            self.title_windows.remove(idx);
        }
        if removed_any && !self.deterministic {
            self.refresh_shader_cache_snapshot();
        }

        if let Some(cap) = pending_frame_cap {
            self.config.frame_cap_mode = cap;
            for win in &self.title_windows {
                win.session.set_frame_cap(cap);
            }
            self.persist_config();
        }
    }
}

fn status_pill(ui: &mut egui::Ui, palette: &ThemePalette, text: &str, warn: bool) {
    let (bg, border, fg) = if warn {
        (
            palette.badge_warn_bg,
            palette.badge_warn_border,
            palette.badge_warn_fg,
        )
    } else {
        (palette.badge_ok_bg, palette.accent, palette.badge_ok_fg)
    };
    egui::Frame::NONE
        .fill(bg)
        .stroke(Stroke::new(1.0, border))
        .corner_radius(CornerRadius::same(6))
        .inner_margin(Margin::symmetric(8, 3))
        .show(ui, |ui| {
            ui.label(RichText::new(text).size(11.0).color(fg));
        });
}

impl eframe::App for NyxiaApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.render_ui_in(ui);
    }
}

fn render_entry_kind_badge(ui: &mut Ui, entry: &LibraryEntry, palette: &ThemePalette) {
    match entry.kind {
        EntryKind::SzvdBase => theme::pill_badge(
            ui,
            entry.kind.badge_label(),
            palette.accent_soft_bg,
            palette.accent_soft,
            palette.border,
        ),
        EntryKind::SzvdDelta => theme::pill_badge(
            ui,
            entry.kind.badge_label(),
            palette.badge_info_bg,
            palette.badge_info_fg,
            palette.badge_info_border,
        ),
        EntryKind::LooseDir => theme::pill_badge(
            ui,
            entry.kind.badge_label(),
            palette.bg_card_elevated,
            palette.text_secondary,
            palette.border_subtle,
        ),
    }
}

fn render_entry_verify_badge(
    ui: &mut Ui,
    entry: &LibraryEntry,
    matching_verify_job: Option<&ActiveJobState>,
    palette: &ThemePalette,
) {
    match &entry.verify_status {
        VerifyStatus::Verified { root_prefix } => {
            theme::pill_badge(
                ui,
                &format!("VERIFIED · {root_prefix}"),
                palette.accent_soft_bg,
                palette.accent_bright,
                palette.border,
            );
        }
        VerifyStatus::Verifying => {
            let pct = matching_verify_job.map_or(0.0, |j| j.progress_fraction() * 100.0);
            theme::pill_badge(
                ui,
                &format!("VERIFYING · {pct:.1}%"),
                palette.badge_warn_bg,
                palette.badge_warn_fg,
                palette.badge_warn_border,
            );
        }
        VerifyStatus::Failed(_) => {
            theme::pill_badge(
                ui,
                "VERIFY FAILED",
                palette.badge_err_bg,
                palette.danger,
                palette.danger,
            );
        }
        VerifyStatus::Unverified => {
            theme::pill_badge(
                ui,
                if entry.kind == EntryKind::LooseDir {
                    "UNPACKED DIR"
                } else {
                    "UNVERIFIED"
                },
                palette.bg_input,
                palette.text_muted,
                palette.border_subtle,
            );
        }
    }
}

fn accent_button<'a>(label: &'a str, palette: &'a ThemePalette) -> AnimatedButton<'a> {
    theme::animated_accent_button(RichText::new(label).strong(), palette)
}

fn danger_button<'a>(label: &'a str, palette: &'a ThemePalette) -> AnimatedButton<'a> {
    theme::animated_danger_button(RichText::new(label).strong(), palette)
}

fn toggle_pill_button<'a>(
    label: &'a str,
    selected: bool,
    palette: &'a ThemePalette,
) -> AnimatedButton<'a> {
    theme::animated_pill_button(RichText::new(label).strong(), selected, palette)
}

fn theme_swatch_button<'a>(
    theme_id: ThemeId,
    selected: bool,
    active_palette: &'a ThemePalette,
) -> AnimatedButton<'a> {
    let preview = theme_id.palette();
    AnimatedButton::new(
        RichText::new(theme_id.label()).size(11.5).strong(),
        ButtonVariant::Custom {
            fill: preview.bg_card,
            hover_fill: preview.bg_hover,
            active_fill: preview.accent_soft_bg,
            text: preview.text_primary,
            hover_text: preview.text_primary,
            border: if selected {
                active_palette.accent_bright
            } else {
                preview.border
            },
            hover_border: if selected {
                active_palette.accent_bright
            } else {
                preview.accent_bright
            },
            base_stroke: if selected { 2.0 } else { 1.0 },
        },
        active_palette,
    )
    .min_size(Vec2::new(160.0, 28.0))
}

fn packer_path_row(
    ui: &mut Ui,
    palette: &ThemePalette,
    label: &str,
    buf: &mut String,
    hint: &str,
    button_label: &str,
) -> bool {
    let mut clicked = false;
    ui.horizontal(|ui| {
        ui.add_sized(
            Vec2::new(136.0, 22.0),
            egui::Label::new(RichText::new(label).color(palette.text_secondary)),
        );
        let input_w = (ui.available_width() - 96.0).max(200.0);
        text_input_with_menu(ui, palette, buf, input_w, hint, false);
        if ui
            .add(theme::animated_button(button_label, palette).min_size(Vec2::new(84.0, 24.0)))
            .clicked()
        {
            clicked = true;
        }
    });
    clicked
}

/// Single-line `TextEdit` with a reliable cross-platform right-click context
/// menu (`Paste`, `Copy`, `Clear`) alongside standard `Ctrl+V`/`C`/`X`/`A`.
fn text_input_with_menu(
    ui: &mut Ui,
    palette: &ThemePalette,
    buf: &mut String,
    width: f32,
    hint: &str,
    password: bool,
) -> egui::Response {
    let resp = ui.add(
        TextEdit::singleline(buf)
            .desired_width(width)
            .hint_text(hint)
            .password(password),
    );
    let edit_id = resp.id;
    resp.context_menu(|ui| {
        if ui
            .add(theme::animated_small_button("Paste", palette))
            .clicked()
        {
            if let Some(pasted) = read_clipboard_text() {
                paste_into_text_edit(ui.ctx(), edit_id, buf, &pasted);
            }
            ui.close();
        }
        if !password
            && ui
                .add(theme::animated_small_button("Copy", palette))
                .clicked()
        {
            let copied = copy_from_text_edit(ui.ctx(), edit_id, buf);
            ui.ctx().copy_text(copied);
            ui.close();
        }
        if ui
            .add(theme::animated_small_button("Clear", palette))
            .clicked()
        {
            buf.clear();
            ui.close();
        }
    });
    resp
}

fn char_to_byte_idx(s: &str, char_idx: usize) -> usize {
    s.char_indices()
        .nth(char_idx)
        .map_or(s.len(), |(byte_idx, _)| byte_idx)
}

fn paste_into_text_edit(ctx: &egui::Context, id: egui::Id, buf: &mut String, pasted: &str) {
    if let Some(mut state) = TextEdit::load_state(ctx, id)
        && let Some(range) = state.cursor.char_range()
    {
        let [start_c, end_c] = range.sorted_cursors();
        let start_u: usize = start_c.index.into();
        let end_u: usize = end_c.index.into();
        let start_b = char_to_byte_idx(buf, start_u);
        let end_b = char_to_byte_idx(buf, end_u);
        buf.replace_range(start_b..end_b, pasted);
        let new_char_idx = start_u + pasted.chars().count();
        let new_c = egui::text::CCursor::new(new_char_idx);
        state
            .cursor
            .set_char_range(Some(egui::text::CCursorRange::one(new_c)));
        state.store(ctx, id);
    } else {
        *buf = pasted.to_string();
    }
}

fn copy_from_text_edit(ctx: &egui::Context, id: egui::Id, buf: &str) -> String {
    if let Some(state) = TextEdit::load_state(ctx, id)
        && let Some(range) = state.cursor.char_range()
        && !range.is_empty()
    {
        let [start_c, end_c] = range.sorted_cursors();
        let start_b = char_to_byte_idx(buf, start_c.index.into());
        let end_b = char_to_byte_idx(buf, end_c.index.into());
        return buf[start_b..end_b].to_string();
    }
    buf.to_string()
}

fn read_clipboard_text() -> Option<String> {
    let mut cb = arboard::Clipboard::new().ok()?;
    let text = cb.get_text().ok()?;
    let cleaned = text.trim_matches(|c| c == '\r' || c == '\n').to_string();
    Some(cleaned)
}

fn stat_card(
    ui: &mut Ui,
    palette: &ThemePalette,
    label: &str,
    value: &str,
    sublabel: &str,
    highlight: bool,
) {
    let frame = if highlight {
        theme::accent_card_frame(palette)
    } else {
        theme::card_frame(palette)
    };
    frame
        .inner_margin(Margin::symmetric(13, 11))
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.spacing_mut().item_spacing.y = 3.0;
            ui.label(
                RichText::new(label)
                    .size(10.0)
                    .strong()
                    .color(palette.text_muted),
            );
            ui.label(
                RichText::new(value)
                    .size(20.0)
                    .strong()
                    .color(if highlight {
                        palette.accent_bright
                    } else {
                        palette.text_primary
                    }),
            );
            ui.label(
                RichText::new(sublabel)
                    .size(11.0)
                    .color(palette.text_secondary),
            );
        });
}

fn render_job_progress_card(ui: &mut Ui, palette: &ThemePalette, job: &ActiveJobState) {
    let frame = match &job.finished {
        Some(JobCompletion::Error(_)) => egui::Frame::NONE
            .fill(palette.badge_err_bg)
            .stroke(Stroke::new(1.0, palette.danger))
            .corner_radius(CornerRadius::same(10))
            .inner_margin(Margin::same(14)),
        _ => theme::accent_card_frame(palette),
    };

    frame.show(ui, |ui| {
        ui.set_min_width(ui.available_width());

        ui.horizontal(|ui| {
            ui.label(
                RichText::new(job.kind.label())
                    .size(15.0)
                    .strong()
                    .color(palette.text_primary),
            );
            let (badge_label, bg, fg, border) = match &job.finished {
                None => (
                    "RUNNING",
                    palette.accent_soft_bg,
                    palette.accent_bright,
                    palette.accent,
                ),
                Some(JobCompletion::Success(_)) => (
                    "COMPLETE",
                    palette.accent_soft_bg,
                    palette.accent_soft,
                    palette.accent,
                ),
                Some(JobCompletion::Cancelled) => (
                    "CANCELLED",
                    palette.badge_warn_bg,
                    palette.badge_warn_fg,
                    palette.badge_warn_border,
                ),
                Some(JobCompletion::Error(_)) => (
                    "FAILED",
                    palette.badge_err_bg,
                    palette.danger,
                    palette.danger,
                ),
            };
            theme::pill_badge(ui, badge_label, bg, fg, border);

            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(
                    RichText::new(&job.target_label)
                        .size(11.5)
                        .color(palette.text_secondary),
                );
            });
        });

        ui.add_space(8.0);

        let frac = job.progress_fraction();
        let pct = frac * 100.0;
        ui.horizontal(|ui| {
            let bar_w = (ui.available_width() - 68.0).max(160.0);
            ui.add(
                ProgressBar::new(frac)
                    .desired_width(bar_w)
                    .desired_height(18.0)
                    .fill(palette.accent)
                    .animate(false),
            );
            ui.label(
                RichText::new(format!("{pct:5.1}%"))
                    .size(14.5)
                    .strong()
                    .color(palette.accent_bright),
            );
        });

        ui.add_space(10.0);

        ui.columns(4, |cols| {
            stat_card(
                &mut cols[0],
                palette,
                "PROCESSED",
                &library::format_iec_bytes(job.snapshot.bytes_done),
                &format!("of {}", library::format_iec_bytes(job.snapshot.bytes_total)),
                false,
            );
            stat_card(
                &mut cols[1],
                palette,
                "THROUGHPUT",
                &format!("{:.1} MB/s", job.mb_per_sec),
                "Multi-threaded pipeline",
                false,
            );
            stat_card(
                &mut cols[2],
                palette,
                "SPACE SAVED",
                &format!("{:.1}%", job.space_saved_pct),
                &format!(
                    "{} written",
                    library::format_iec_bytes(job.snapshot.written_bytes)
                ),
                true,
            );
            stat_card(
                &mut cols[3],
                palette,
                "ETA",
                &job.eta_text,
                &format!(
                    "{} / {} files",
                    job.snapshot.files_done, job.snapshot.files_total
                ),
                false,
            );
        });

        ui.add_space(8.0);
        ui.label(
            RichText::new(&job.status_message)
                .size(12.0)
                .color(palette.text_secondary),
        );
    });
}

#[cfg(test)]
mod tests {
    use super::validate_https_url;

    #[test]
    fn validate_https_url_accepts_github_issue_url() {
        let url = "https://github.com/jdominick05/nyxia/issues/new?template=hardware_report.yml";
        assert_eq!(validate_https_url(url), Ok(url));
    }

    #[test]
    fn validate_https_url_rejects_unsafe_or_malformed_urls() {
        assert!(validate_https_url("http://github.com/jdominick05/nyxia").is_err());
        assert!(validate_https_url("file:///C:/Windows/System32/calc.exe").is_err());
        assert!(validate_https_url("https://").is_err());
        assert!(validate_https_url("https://github.com/foo bar").is_err());
        assert!(validate_https_url("https://github.com/foo\"bar").is_err());
        assert!(validate_https_url("https://github.com/foo'bar").is_err());
        assert!(validate_https_url("https://github.com/foo`bar").is_err());
        assert!(validate_https_url("https://github.com/foo\\bar").is_err());
        assert!(validate_https_url("https://github.com/foo\nbar").is_err());
    }
}
