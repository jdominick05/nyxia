//! Interactive and headless-capable `egui` UI for Nyxia.
//!
//! [`NyxiaApp`] implements both [`eframe::App`] (for the live desktop window)
//! and [`NyxiaApp::render_ui`] (for deterministic headless PNG captures).

use std::path::PathBuf;
use std::time::Duration;

use egui::{
    Align2, Color32, CornerRadius, Margin, ProgressBar, RichText, ScrollArea, Stroke, TextEdit, Ui,
    Vec2, Window,
};
use nyxia_vfs::SzvdOptions;

use crate::config::{
    self, ConfigStorageStatus, NyxiaConfig, default_thread_count, resolve_portable_config_path,
};
use crate::jobs::{ActiveJobState, JobCompletion, JobManager};
use crate::library::{
    self, EntryKind, LibraryEntry, VerifyStatus, format_iec_bytes, synthetic_showcase_entries,
};
use crate::smoke::{SmokeReport, VulkanDeviceSummary};
use crate::theme::{
    self, AMBER, AMBER_DARK_FILL, BG_INPUT, BG_OBSIDIAN, BG_SIDEBAR, BG_SURFACE,
    BG_SURFACE_ELEVATED, BORDER_EMERALD, BORDER_SUBTLE, EMERALD, EMERALD_BRIGHT, EMERALD_DARK_FILL,
    EMERALD_SOFT, RED, RED_DARK_FILL, TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY,
};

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
    pub new_dir_input: String,
    pub inspect_entry: Option<LibraryEntry>,
    pub launch_modal_entry: Option<LibraryEntry>,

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

    // Deterministic capture mode disables background probing/timers for golden PNGs.
    deterministic: bool,
    theme_applied: bool,
}

impl NyxiaApp {
    /// Construct the live desktop application, loading `nyxia-config.json` from
    /// next to the executable and scanning configured library folders.
    #[must_use]
    pub fn new_live(cc: &eframe::CreationContext<'_>) -> Self {
        theme::apply_nyxia_theme(&cc.egui_ctx, false);

        let config_path = resolve_portable_config_path();
        let (config, config_status) = config::load_config(&config_path);
        let config_feedback = match &config_status {
            ConfigStorageStatus::InMemoryFallback { reason, .. } => {
                Some(Err(format!("In-memory defaults ({reason})")))
            }
            _ => None,
        };

        let mut jobs = JobManager::new();
        jobs.probe_devices_async();
        let library_scanning = !config.library_dirs.is_empty();
        if library_scanning {
            jobs.scan_library_async(config.library_dirs.clone());
        }

        Self {
            active_tab: Tab::Library,
            packer_chunk_kib: config.default_chunk_kib,
            packer_zstd_level: config.default_zstd_level,
            packer_threads: config.default_threads,
            packer_align_4k: config.align_4k,
            config,
            config_status,
            config_feedback,
            library_entries: Vec::new(),
            scan_warnings: Vec::new(),
            search_query: String::new(),
            new_dir_input: String::new(),
            inspect_entry: None,
            launch_modal_entry: None,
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
            deterministic: false,
            theme_applied: true,
        }
    }

    /// Construct a deterministic synthetic showcase state for `--dump-ui-png`
    /// golden PNG regression tests (zero real titles or host GPU calls).
    #[must_use]
    pub fn new_showcase(tab: Tab) -> Self {
        let mut jobs = JobManager::new();
        if tab == Tab::Packer {
            jobs.active_job = Some(crate::jobs::synthetic_showcase_job());
        }

        let showcase_cfg = NyxiaConfig {
            version: config::CONFIG_VERSION,
            library_dirs: vec![PathBuf::from("./library"), PathBuf::from("./homebrew")],
            default_chunk_kib: 128,
            default_zstd_level: 3,
            default_threads: 8,
            align_4k: false,
            selected_device: 0,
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
            library_entries: synthetic_showcase_entries(),
            scan_warnings: Vec::new(),
            search_query: String::new(),
            new_dir_input: "./homebrew_packs".to_string(),
            inspect_entry: None,
            launch_modal_entry: None,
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
            deterministic: true,
            theme_applied: false,
        }
    }

    /// Render the complete Nyxia UI into `ctx` (used by headless PNG capture
    /// and shared with [`eframe::App::ui`]).
    pub fn render_ui(&mut self, ctx: &egui::Context) {
        if !self.theme_applied {
            theme::apply_nyxia_theme(ctx, self.deterministic);
            self.theme_applied = true;
        }
        ctx.root_ui(|ui| self.render_ui_in(ui));
    }

    /// Render the Nyxia UI inside a root [`egui::Ui`].
    pub fn render_ui_in(&mut self, ui: &mut Ui) {
        if !self.theme_applied {
            theme::apply_nyxia_theme(ui.ctx(), self.deterministic);
            self.theme_applied = true;
        }

        if !self.deterministic {
            self.poll_background(ui.ctx());
        }

        self.render_sidebar(ui);

        egui::CentralPanel::default()
            .frame(
                egui::Frame::NONE
                    .fill(BG_OBSIDIAN)
                    .inner_margin(Margin::symmetric(22, 18)),
            )
            .show(ui, |ui| match self.active_tab {
                Tab::Library => self.render_library_tab(ui),
                Tab::Packer => self.render_packer_tab(ui),
                Tab::Settings => self.render_settings_tab(ui),
            });

        self.render_modals(ui.ctx());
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
            || self.smoke_running
            || self.devices_probing
            || self.library_scanning
        {
            ctx.request_repaint_after(Duration::from_millis(60));
        }
    }

    fn rescan_library(&mut self) {
        if self.deterministic {
            return;
        }
        self.library_scanning = true;
        self.jobs
            .scan_library_async(self.config.library_dirs.clone());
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

    fn render_sidebar(&mut self, ui: &mut Ui) {
        egui::Panel::left("nyxia_sidebar")
            .resizable(false)
            .exact_size(214.0)
            .show_separator_line(false)
            .frame(
                egui::Frame::NONE
                    .fill(BG_SIDEBAR)
                    .stroke(Stroke::new(1.0, BORDER_SUBTLE))
                    .inner_margin(Margin::symmetric(14, 18)),
            )
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    theme::paint_nx_badge(ui, 40.0);
                    ui.add_space(4.0);
                    ui.vertical(|ui| {
                        ui.spacing_mut().item_spacing.y = 1.0;
                        ui.label(
                            RichText::new("NYXIA")
                                .size(20.0)
                                .strong()
                                .color(TEXT_PRIMARY),
                        );
                        ui.label(
                            RichText::new("XBOX SERIES X|S")
                                .size(9.5)
                                .strong()
                                .color(EMERALD_BRIGHT),
                        );
                    });
                });

                ui.add_space(12.0);
                let (line_rect, _) = ui.allocate_exact_size(
                    Vec2::new(ui.available_width(), 2.0),
                    egui::Sense::hover(),
                );
                ui.painter().rect_filled(line_rect, 1.0, BORDER_EMERALD);
                ui.add_space(12.0);

                ui.label(
                    RichText::new("NAVIGATION")
                        .size(10.0)
                        .strong()
                        .color(TEXT_MUTED),
                );
                ui.add_space(4.0);

                self.nav_button(ui, Tab::Library, "Game Library", "Browse .szvd & folders");
                ui.add_space(4.0);
                self.nav_button(ui, Tab::Packer, ".szvd Packer", "Compress, delta & verify");
                ui.add_space(4.0);
                self.nav_button(ui, Tab::Settings, "Settings", "Portable config & GPU");

                ui.with_layout(egui::Layout::bottom_up(egui::Align::Min), |ui| {
                    ui.add_space(2.0);
                    ui.label(
                        RichText::new("Gantry VkHost · Vulkan 1.3")
                            .size(10.5)
                            .color(TEXT_MUTED),
                    );
                    ui.label(
                        RichText::new(self.config_status.summary_label())
                            .size(10.5)
                            .color(TEXT_SECONDARY),
                    );
                    ui.add_space(4.0);
                    ui.horizontal(|ui| {
                        theme::pill_badge(
                            ui,
                            "PORTABLE",
                            EMERALD_DARK_FILL,
                            EMERALD_SOFT,
                            BORDER_EMERALD,
                        );
                        theme::pill_badge(
                            ui,
                            "PRE-ALPHA",
                            AMBER_DARK_FILL,
                            AMBER,
                            Color32::from_rgb(146, 92, 14),
                        );
                    });
                });
            });
    }

    fn nav_button(&mut self, ui: &mut Ui, tab: Tab, title: &str, subtitle: &str) {
        let selected = self.active_tab == tab;
        let fill = if selected {
            EMERALD_DARK_FILL
        } else {
            BG_SURFACE
        };
        let stroke = if selected {
            Stroke::new(1.2, EMERALD)
        } else {
            Stroke::new(1.0, BORDER_SUBTLE)
        };

        let resp = egui::Frame::NONE
            .fill(fill)
            .stroke(stroke)
            .corner_radius(CornerRadius::same(8))
            .inner_margin(Margin::symmetric(11, 9))
            .show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                ui.vertical(|ui| {
                    ui.spacing_mut().item_spacing.y = 2.0;
                    ui.label(RichText::new(title).size(13.5).strong().color(if selected {
                        EMERALD_SOFT
                    } else {
                        TEXT_PRIMARY
                    }));
                    ui.label(RichText::new(subtitle).size(10.5).color(TEXT_MUTED));
                });
            })
            .response
            .interact(egui::Sense::click());

        if resp.clicked() {
            self.active_tab = tab;
        }
    }

    fn render_library_tab(&mut self, ui: &mut Ui) {
        ui.horizontal(|ui| {
            ui.vertical(|ui| {
                ui.spacing_mut().item_spacing.y = 2.0;
                ui.label(
                    RichText::new("Game Library")
                        .size(22.0)
                        .strong()
                        .color(TEXT_PRIMARY),
                );
                ui.label(
                    RichText::new(
                        "Portable .szvd virtual disks, delta overlays, and loose title directories",
                    )
                    .size(12.0)
                    .color(TEXT_MUTED),
                );
            });
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui
                    .add(
                        egui::Button::new(RichText::new("Rescan").color(EMERALD_SOFT).strong())
                            .fill(EMERALD_DARK_FILL)
                            .stroke(Stroke::new(1.0, BORDER_EMERALD)),
                    )
                    .clicked()
                {
                    self.rescan_library();
                }
                if ui.button("Add Folder...").clicked() {
                    self.active_tab = Tab::Settings;
                }
            });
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
                "TOTAL TITLES",
                &total_count.to_string(),
                &format!("{szvd_count} .szvd · {loose_count} loose"),
                false,
            );
            stat_card(
                &mut cols[1],
                "LOGICAL SIZE",
                &format_iec_bytes(total_logical),
                "Uncompressed footprint",
                false,
            );
            stat_card(
                &mut cols[2],
                "ON-DISK SIZE",
                &format_iec_bytes(total_disk),
                "Actual host storage",
                false,
            );
            stat_card(
                &mut cols[3],
                "SPACE SAVED",
                &format!("{saved_pct:.1}%"),
                &format!("{} reclaimed", format_iec_bytes(total_saved)),
                true,
            );
        });

        ui.add_space(10.0);

        // Search + folder add strip
        theme::card_frame()
            .inner_margin(Margin::symmetric(12, 9))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Filter:").color(TEXT_SECONDARY).size(12.5));
                    ui.add(
                        TextEdit::singleline(&mut self.search_query)
                            .desired_width(290.0)
                            .hint_text("Search titles or paths..."),
                    );

                    ui.add_space(10.0);
                    ui.label(
                        RichText::new("Add folder:")
                            .color(TEXT_SECONDARY)
                            .size(12.5),
                    );
                    ui.add(
                        TextEdit::singleline(&mut self.new_dir_input)
                            .desired_width(220.0)
                            .hint_text("Path to .szvd / titles folder"),
                    );
                    if ui.button("+ Add").clicked() {
                        let trimmed = self.new_dir_input.trim();
                        if !trimmed.is_empty() {
                            let pb = PathBuf::from(trimmed);
                            if !self.config.library_dirs.contains(&pb) {
                                self.config.library_dirs.push(pb);
                                self.persist_config();
                                self.rescan_library();
                            }
                            self.new_dir_input.clear();
                        }
                    }
                });
            });

        ui.add_space(8.0);

        if !self.scan_warnings.is_empty() {
            egui::Frame::NONE
                .fill(AMBER_DARK_FILL)
                .stroke(Stroke::new(1.0, AMBER))
                .corner_radius(CornerRadius::same(8))
                .inner_margin(Margin::symmetric(12, 8))
                .show(ui, |ui| {
                    ui.label(
                        RichText::new(self.scan_warnings[0].as_str())
                            .size(12.0)
                            .color(AMBER),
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
                query.is_empty()
                    || e.display_name.to_ascii_lowercase().contains(&query)
                    || e.path
                        .to_string_lossy()
                        .to_ascii_lowercase()
                        .contains(&query)
            })
            .map(|(i, _)| i)
            .collect();

        if matching_indices.is_empty() {
            theme::card_frame().show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                ui.vertical_centered(|ui| {
                    ui.add_space(28.0);
                    ui.label(
                        RichText::new("No titles found in configured library directories")
                            .size(15.0)
                            .strong()
                            .color(TEXT_PRIMARY),
                    );
                    ui.add_space(4.0);
                    ui.label(
                        RichText::new(
                            "Add a folder above (or in Settings) containing .szvd archives or loose title folders, or pack one in the .szvd Packer tab.",
                        )
                        .size(12.0)
                        .color(TEXT_MUTED),
                    );
                    ui.add_space(28.0);
                });
            });
            return;
        }

        let mut verify_request: Option<usize> = None;
        let mut inspect_request: Option<usize> = None;
        let mut launch_request: Option<usize> = None;
        let job_running = self.jobs.is_job_running();

        ScrollArea::vertical()
            .auto_shrink([false, false])
            .show(ui, |ui| {
                for idx in matching_indices {
                    let entry = &self.library_entries[idx];
                    theme::card_frame().show(ui, |ui| {
                        ui.set_min_width(ui.available_width());

                        // Top row: Name + badges on left, action buttons on right
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new(&entry.display_name)
                                    .size(15.5)
                                    .strong()
                                    .color(TEXT_PRIMARY),
                            );
                            match entry.kind {
                                EntryKind::SzvdBase => theme::pill_badge(
                                    ui,
                                    entry.kind.badge_label(),
                                    EMERALD_DARK_FILL,
                                    EMERALD_SOFT,
                                    BORDER_EMERALD,
                                ),
                                EntryKind::SzvdDelta => theme::pill_badge(
                                    ui,
                                    entry.kind.badge_label(),
                                    Color32::from_rgb(12, 34, 52),
                                    Color32::from_rgb(125, 211, 252),
                                    Color32::from_rgb(14, 116, 144),
                                ),
                                EntryKind::LooseDir => theme::pill_badge(
                                    ui,
                                    entry.kind.badge_label(),
                                    BG_SURFACE_ELEVATED,
                                    TEXT_SECONDARY,
                                    BORDER_SUBTLE,
                                ),
                            }

                            match &entry.verify_status {
                                VerifyStatus::Verified { root_prefix } => {
                                    theme::pill_badge(
                                        ui,
                                        &format!("VERIFIED · {root_prefix}"),
                                        EMERALD_DARK_FILL,
                                        EMERALD_BRIGHT,
                                        BORDER_EMERALD,
                                    );
                                }
                                VerifyStatus::Verifying => {
                                    theme::pill_badge(
                                        ui,
                                        "VERIFYING...",
                                        AMBER_DARK_FILL,
                                        AMBER,
                                        AMBER,
                                    );
                                }
                                VerifyStatus::Failed(_) => {
                                    theme::pill_badge(ui, "VERIFY FAILED", RED_DARK_FILL, RED, RED);
                                }
                                VerifyStatus::Unverified => {
                                    theme::pill_badge(
                                        ui,
                                        if entry.kind == EntryKind::LooseDir {
                                            "UNPACKED DIR"
                                        } else {
                                            "UNVERIFIED"
                                        },
                                        BG_INPUT,
                                        TEXT_MUTED,
                                        BORDER_SUBTLE,
                                    );
                                }
                            }

                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    if ui
                                        .add(
                                            egui::Button::new(
                                                RichText::new("Launch")
                                                    .color(EMERALD_SOFT)
                                                    .strong(),
                                            )
                                            .fill(EMERALD_DARK_FILL)
                                            .stroke(Stroke::new(1.0, BORDER_EMERALD)),
                                        )
                                        .clicked()
                                    {
                                        launch_request = Some(idx);
                                    }
                                    if ui.button("Inspect").clicked() {
                                        inspect_request = Some(idx);
                                    }
                                    let can_verify =
                                        entry.kind != EntryKind::LooseDir && !job_running;
                                    if ui
                                        .add_enabled(can_verify, egui::Button::new("Verify"))
                                        .clicked()
                                    {
                                        verify_request = Some(idx);
                                    }
                                },
                            );
                        });

                        ui.add_space(4.0);

                        // Metadata row
                        ui.horizontal_wrapped(|ui| {
                            ui.label(
                                RichText::new(entry.path.display().to_string())
                                    .size(11.5)
                                    .color(TEXT_MUTED),
                            );
                            ui.label(RichText::new("·").color(TEXT_MUTED));
                            let meta_summary = if entry.kind == EntryKind::LooseDir {
                                format!("{} files · {} dirs", entry.file_count, entry.dir_count)
                            } else {
                                format!(
                                    "{} files · {} chunks ({} KiB)",
                                    entry.file_count,
                                    entry.chunk_count,
                                    entry.chunk_size / 1024
                                )
                            };
                            ui.label(RichText::new(meta_summary).size(11.5).color(TEXT_SECONDARY));

                            if !entry.delta_overlays.is_empty() {
                                ui.label(RichText::new("·").color(TEXT_MUTED));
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
                                    RichText::new(format!("Overlays: {}", names.join(", ")))
                                        .size(11.5)
                                        .color(EMERALD_BRIGHT),
                                );
                            }
                        });

                        ui.add_space(6.0);

                        // Space-saved bar row
                        let ratio_on_disk = if entry.logical_bytes > 0 {
                            (entry.container_bytes as f32 / entry.logical_bytes as f32)
                                .clamp(0.0, 1.0)
                        } else {
                            1.0
                        };
                        let saved = entry.space_saved_pct();
                        ui.horizontal(|ui| {
                            ui.add(
                                ProgressBar::new(ratio_on_disk)
                                    .desired_width(240.0)
                                    .desired_height(8.0)
                                    .fill(if saved > 1.0 { EMERALD } else { TEXT_MUTED }),
                            );
                            ui.label(
                                RichText::new(format!(
                                    "{} on disk / {} logical",
                                    format_iec_bytes(entry.container_bytes),
                                    format_iec_bytes(entry.logical_bytes),
                                ))
                                .size(11.5)
                                .color(TEXT_SECONDARY),
                            );
                            if saved > 0.05 {
                                ui.label(
                                    RichText::new(format!("({saved:.1}% saved)"))
                                        .size(11.5)
                                        .strong()
                                        .color(EMERALD_BRIGHT),
                                );
                            }
                        });
                    });
                    ui.add_space(6.0);
                }
            });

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
        if let Some(idx) = inspect_request {
            self.inspect_entry = self.library_entries.get(idx).cloned();
        }
        if let Some(idx) = launch_request {
            self.launch_modal_entry = self.library_entries.get(idx).cloned();
        }
    }

    fn render_packer_tab(&mut self, ui: &mut Ui) {
        ui.vertical(|ui| {
            ui.spacing_mut().item_spacing.y = 2.0;
            ui.label(
                RichText::new(".szvd Archive & Delta Manager")
                    .size(22.0)
                    .strong()
                    .color(TEXT_PRIMARY),
            );
            ui.label(
                RichText::new(
                    "Multi-threaded seekable Zstd compression, delta overlays, and BLAKE3 Merkle verification",
                )
                .size(12.0)
                .color(TEXT_MUTED),
            );
        });

        ui.add_space(10.0);

        // Mode toggle strip
        ui.horizontal(|ui| {
            for mode in [PackerMode::Pack, PackerMode::Delta, PackerMode::Verify] {
                let selected = self.packer_mode == mode;
                let btn =
                    egui::Button::new(RichText::new(mode.label()).strong().color(if selected {
                        EMERALD_SOFT
                    } else {
                        TEXT_SECONDARY
                    }))
                    .fill(if selected {
                        EMERALD_DARK_FILL
                    } else {
                        BG_SURFACE
                    })
                    .stroke(Stroke::new(
                        1.0,
                        if selected { EMERALD } else { BORDER_SUBTLE },
                    ));
                if ui.add(btn).clicked() {
                    self.packer_mode = mode;
                    self.packer_validation_err = None;
                }
            }
        });

        ui.add_space(10.0);

        let is_running = self.jobs.is_job_running();

        // Configuration card
        theme::card_frame().show(ui, |ui| {
            ui.set_min_width(ui.available_width());

            egui::Grid::new("packer_paths_grid")
                .num_columns(2)
                .spacing([14.0, 8.0])
                .show(ui, |ui| match self.packer_mode {
                    PackerMode::Pack => {
                        ui.label(RichText::new("Input Folder").color(TEXT_SECONDARY));
                        ui.add(
                            TextEdit::singleline(&mut self.pack_input_dir)
                                .desired_width(640.0)
                                .hint_text("./dumped_title_folder"),
                        );
                        ui.end_row();

                        ui.label(RichText::new("Output .szvd").color(TEXT_SECONDARY));
                        ui.add(
                            TextEdit::singleline(&mut self.pack_output_szvd)
                                .desired_width(640.0)
                                .hint_text("./library/title.szvd"),
                        );
                        ui.end_row();
                    }
                    PackerMode::Delta => {
                        ui.label(RichText::new("Base .szvd").color(TEXT_SECONDARY));
                        ui.add(
                            TextEdit::singleline(&mut self.delta_base_szvd)
                                .desired_width(640.0)
                                .hint_text("./library/base.szvd"),
                        );
                        ui.end_row();

                        ui.label(RichText::new("Updated Folder").color(TEXT_SECONDARY));
                        ui.add(
                            TextEdit::singleline(&mut self.delta_updated_dir)
                                .desired_width(640.0)
                                .hint_text("./updated_title_folder"),
                        );
                        ui.end_row();

                        ui.label(RichText::new("Output Delta .szvd").color(TEXT_SECONDARY));
                        ui.add(
                            TextEdit::singleline(&mut self.delta_output_szvd)
                                .desired_width(640.0)
                                .hint_text("./library/update_delta.szvd"),
                        );
                        ui.end_row();
                    }
                    PackerMode::Verify => {
                        ui.label(RichText::new("Target .szvd").color(TEXT_SECONDARY));
                        ui.add(
                            TextEdit::singleline(&mut self.verify_target_szvd)
                                .desired_width(640.0)
                                .hint_text("./library/title.szvd"),
                        );
                        ui.end_row();

                        ui.label(RichText::new("Base .szvd (optional)").color(TEXT_SECONDARY));
                        ui.add(
                            TextEdit::singleline(&mut self.verify_base_szvd)
                                .desired_width(640.0)
                                .hint_text("Required only when verifying a delta overlay"),
                        );
                        ui.end_row();
                    }
                });

            ui.add_space(10.0);

            if self.packer_mode != PackerMode::Verify {
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new("Chunk Size:").color(TEXT_SECONDARY));
                    for kib in [64u32, 128, 256] {
                        let active = self.packer_chunk_kib == kib;
                        if ui
                            .add_enabled(
                                self.packer_mode == PackerMode::Pack,
                                egui::Button::new(
                                    RichText::new(format!("{kib} KiB")).color(if active {
                                        EMERALD_SOFT
                                    } else {
                                        TEXT_PRIMARY
                                    }),
                                )
                                .fill(if active {
                                    EMERALD_DARK_FILL
                                } else {
                                    BG_SURFACE_ELEVATED
                                })
                                .stroke(Stroke::new(
                                    1.0,
                                    if active { EMERALD } else { BORDER_SUBTLE },
                                )),
                            )
                            .clicked()
                        {
                            self.packer_chunk_kib = kib;
                        }
                    }

                    ui.add_space(14.0);
                    ui.label(RichText::new("Zstd Level:").color(TEXT_SECONDARY));
                    for (label, lvl) in [("Fast 1", 1), ("Balanced 3", 3), ("Compact 6", 6)] {
                        let active = self.packer_zstd_level == lvl;
                        if ui
                            .add(
                                egui::Button::new(RichText::new(label).color(if active {
                                    EMERALD_SOFT
                                } else {
                                    TEXT_PRIMARY
                                }))
                                .fill(if active {
                                    EMERALD_DARK_FILL
                                } else {
                                    BG_SURFACE_ELEVATED
                                })
                                .stroke(Stroke::new(
                                    1.0,
                                    if active { EMERALD } else { BORDER_SUBTLE },
                                )),
                            )
                            .clicked()
                        {
                            self.packer_zstd_level = lvl;
                        }
                    }
                    ui.add(egui::Slider::new(&mut self.packer_zstd_level, 1..=19));
                });

                ui.add_space(6.0);
            }

            ui.horizontal(|ui| {
                ui.label(RichText::new("Worker Threads:").color(TEXT_SECONDARY));
                ui.add(
                    egui::DragValue::new(&mut self.packer_threads)
                        .range(1..=nyxia_vfs::MAX_THREADS)
                        .speed(0.25),
                );
                ui.add_space(14.0);
                if self.packer_mode != PackerMode::Verify {
                    ui.checkbox(&mut self.packer_align_4k, "4 KiB Align Physical Chunks");
                }

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui
                        .add_enabled(
                            is_running,
                            egui::Button::new(RichText::new("Cancel").color(RED).strong())
                                .fill(RED_DARK_FILL)
                                .stroke(Stroke::new(1.0, RED)),
                        )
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
                        .add_enabled(
                            !is_running,
                            egui::Button::new(
                                RichText::new(start_label).color(EMERALD_SOFT).strong(),
                            )
                            .fill(EMERALD_DARK_FILL)
                            .stroke(Stroke::new(1.2, EMERALD)),
                        )
                        .clicked()
                    {
                        self.start_packer_job();
                    }
                });
            });

            if let Some(err) = &self.packer_validation_err {
                ui.add_space(6.0);
                ui.label(RichText::new(err).size(12.0).color(RED));
            }
        });

        ui.add_space(12.0);

        // Live progress card
        if let Some(job) = &self.jobs.active_job {
            render_job_progress_card(ui, job);
        } else {
            theme::card_frame().show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                ui.label(
                    RichText::new("No active operation")
                        .size(14.0)
                        .strong()
                        .color(TEXT_PRIMARY),
                );
                ui.label(
                    RichText::new(
                        "Choose an input folder and output .szvd above, then click Start Pack to stream, deduplicate, and compress chunks with live MB/s and ETA.",
                    )
                    .size(12.0)
                    .color(TEXT_MUTED),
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

    fn render_settings_tab(&mut self, ui: &mut Ui) {
        ui.vertical(|ui| {
            ui.spacing_mut().item_spacing.y = 2.0;
            ui.label(
                RichText::new("System & Settings")
                    .size(22.0)
                    .strong()
                    .color(TEXT_PRIMARY),
            );
            ui.label(
                RichText::new(
                    "Portable zero-installer config beside executable and Gantry Vulkan 1.3 GPU hardware",
                )
                .size(12.0)
                .color(TEXT_MUTED),
            );
        });

        ui.add_space(10.0);

        ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            // Card 1: Portable config & Library folders
            theme::card_frame().show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("Portable Configuration")
                            .size(15.5)
                            .strong()
                            .color(TEXT_PRIMARY),
                    );
                    let is_fallback = matches!(
                        self.config_status,
                        ConfigStorageStatus::InMemoryFallback { .. }
                    );
                    theme::pill_badge(
                        ui,
                        self.config_status.summary_label(),
                        if is_fallback {
                            AMBER_DARK_FILL
                        } else {
                            EMERALD_DARK_FILL
                        },
                        if is_fallback { AMBER } else { EMERALD_SOFT },
                        if is_fallback { AMBER } else { BORDER_EMERALD },
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .add(
                                egui::Button::new(
                                    RichText::new("Save Config").color(EMERALD_SOFT).strong(),
                                )
                                .fill(EMERALD_DARK_FILL)
                                .stroke(Stroke::new(1.0, BORDER_EMERALD)),
                            )
                            .clicked()
                        {
                            self.config.default_chunk_kib = self.packer_chunk_kib;
                            self.config.default_zstd_level = self.packer_zstd_level;
                            self.config.default_threads = self.packer_threads;
                            self.config.align_4k = self.packer_align_4k;
                            self.persist_config();
                        }
                        if ui.button("Reset Defaults").clicked() {
                            self.config = NyxiaConfig::default();
                            self.packer_chunk_kib = self.config.default_chunk_kib;
                            self.packer_zstd_level = self.config.default_zstd_level;
                            self.packer_threads = default_thread_count();
                            self.packer_align_4k = self.config.align_4k;
                            self.persist_config();
                            self.rescan_library();
                        }
                    });
                });

                ui.add_space(4.0);
                ui.label(
                    RichText::new(format!(
                        "Config file: {} (schema v{})",
                        self.config_status.path().display(),
                        self.config.version
                    ))
                    .size(12.0)
                    .color(TEXT_SECONDARY),
                );
                if let Some(feedback) = &self.config_feedback {
                    let (msg, color) = match feedback {
                        Ok(s) => (s.as_str(), EMERALD_BRIGHT),
                        Err(e) => (e.as_str(), AMBER),
                    };
                    ui.label(RichText::new(msg).size(11.5).color(color));
                }

                ui.add_space(8.0);
                ui.label(
                    RichText::new("Library Folders")
                        .size(13.0)
                        .strong()
                        .color(TEXT_PRIMARY),
                );

                let mut remove_idx: Option<usize> = None;
                for (i, dir) in self.config.library_dirs.iter().enumerate() {
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(dir.display().to_string())
                                .size(12.0)
                                .color(TEXT_SECONDARY),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.button("Remove").clicked() {
                                remove_idx = Some(i);
                            }
                        });
                    });
                }
                if let Some(idx) = remove_idx {
                    self.config.library_dirs.remove(idx);
                    self.persist_config();
                    self.rescan_library();
                }

                ui.horizontal(|ui| {
                    ui.add(
                        TextEdit::singleline(&mut self.new_dir_input)
                            .desired_width(420.0)
                            .hint_text("Enter library folder path..."),
                    );
                    if ui.button("+ Add Folder").clicked() {
                        let trimmed = self.new_dir_input.trim();
                        if !trimmed.is_empty() {
                            let pb = PathBuf::from(trimmed);
                            if !self.config.library_dirs.contains(&pb) {
                                self.config.library_dirs.push(pb);
                                self.persist_config();
                                self.rescan_library();
                            }
                            self.new_dir_input.clear();
                        }
                    }
                    if ui.button("Rescan Now").clicked() {
                        self.rescan_library();
                    }
                });
            });

            ui.add_space(12.0);

            // Card 2: Gantry Vulkan 1.3 GPU & Validation Self-Test
            theme::card_frame().show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("Gantry Vulkan 1.3 GPU & Validation Self-Test")
                            .size(15.5)
                            .strong()
                            .color(TEXT_PRIMARY),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .add_enabled(
                                !self.smoke_running,
                                egui::Button::new(
                                    RichText::new(if self.smoke_running {
                                        "Running Smoke Test..."
                                    } else {
                                        "Run Vulkan Validation Smoke Test"
                                    })
                                    .color(EMERALD_SOFT)
                                    .strong(),
                                )
                                .fill(EMERALD_DARK_FILL)
                                .stroke(Stroke::new(1.2, EMERALD)),
                            )
                            .clicked()
                            && !self.deterministic
                        {
                            self.smoke_running = true;
                            self.jobs
                                .start_smoke_async(Some(self.config.selected_device), true);
                        }

                        if ui
                            .add_enabled(!self.devices_probing, egui::Button::new("Refresh GPUs"))
                            .clicked()
                            && !self.deterministic
                        {
                            self.devices_probing = true;
                            self.jobs.probe_devices_async();
                        }
                    });
                });

                ui.add_space(8.0);

                if self.devices.is_empty() {
                    ui.label(
                        RichText::new(if self.devices_probing {
                            "Probing Vulkan 1.3 physical devices via Gantry VkHost..."
                        } else {
                            "No Vulkan 1.3 adapters detected on this host."
                        })
                        .size(12.0)
                        .color(TEXT_MUTED),
                    );
                } else {
                    let mut select_device: Option<usize> = None;
                    for dev in &self.devices {
                        let selected = self.config.selected_device == dev.index;
                        let frame = if selected {
                            theme::accent_card_frame()
                        } else {
                            theme::card_frame()
                        };
                        frame.inner_margin(Margin::symmetric(12, 10)).show(ui, |ui| {
                            ui.set_min_width(ui.available_width());
                            ui.horizontal(|ui| {
                                theme::pill_badge(
                                    ui,
                                    &format!("GPU {}", dev.index),
                                    EMERALD_DARK_FILL,
                                    EMERALD_SOFT,
                                    BORDER_EMERALD,
                                );
                                ui.label(
                                    RichText::new(&dev.name)
                                        .size(13.5)
                                        .strong()
                                        .color(TEXT_PRIMARY),
                                );
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        if selected {
                                            theme::pill_badge(
                                                ui,
                                                "SELECTED",
                                                EMERALD_DARK_FILL,
                                                EMERALD_BRIGHT,
                                                EMERALD,
                                            );
                                        } else if ui.button("Select").clicked() {
                                            select_device = Some(dev.index);
                                        }
                                    },
                                );
                            });
                            ui.add_space(4.0);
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
                                    .color(TEXT_SECONDARY),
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
                                .fill(EMERALD_DARK_FILL)
                                .stroke(Stroke::new(1.0, EMERALD))
                                .corner_radius(CornerRadius::same(8))
                                .inner_margin(Margin::symmetric(12, 9))
                                .show(ui, |ui| {
                                    ui.set_min_width(ui.available_width());
                                    ui.horizontal_wrapped(|ui| {
                                        theme::pill_badge(
                                            ui,
                                            "SMOKE PASS",
                                            BG_OBSIDIAN,
                                            EMERALD_BRIGHT,
                                            EMERALD,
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
                                            .color(TEXT_PRIMARY),
                                        );
                                    });
                                });
                        }
                        Err(err) => {
                            egui::Frame::NONE
                                .fill(RED_DARK_FILL)
                                .stroke(Stroke::new(1.0, RED))
                                .corner_radius(CornerRadius::same(8))
                                .inner_margin(Margin::symmetric(12, 9))
                                .show(ui, |ui| {
                                    ui.set_min_width(ui.available_width());
                                    ui.label(
                                        RichText::new(format!("Vulkan Smoke Failed: {err}"))
                                            .size(12.0)
                                            .color(RED),
                                    );
                                });
                        }
                    }
                }
            });
        });
    }

    fn render_modals(&mut self, ctx: &egui::Context) {
        let mut close_inspect = false;
        if let Some(entry) = &self.inspect_entry {
            Window::new(format!("Inspect — {}", entry.display_name))
                .collapsible(false)
                .resizable(false)
                .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
                .fixed_size(Vec2::new(520.0, 0.0))
                .show(ctx, |ui| {
                    ui.label(
                        RichText::new(entry.path.display().to_string())
                            .size(12.0)
                            .color(TEXT_MUTED),
                    );
                    ui.add_space(8.0);
                    egui::Grid::new("inspect_grid")
                        .num_columns(2)
                        .spacing([18.0, 6.0])
                        .show(ui, |ui| {
                            ui.label("Kind");
                            ui.label(entry.kind.badge_label());
                            ui.end_row();
                            ui.label("Logical Size");
                            ui.label(format_iec_bytes(entry.logical_bytes));
                            ui.end_row();
                            ui.label("On-Disk Size");
                            ui.label(format!(
                                "{} ({:.1}% saved)",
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
                            ui.label("Chunks (Zstd / Raw / Zero / ParentRef)");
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
                                    .size(11.0)
                                    .color(EMERALD_SOFT),
                            );
                            ui.end_row();
                        });
                    ui.add_space(10.0);
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.button("Close").clicked() {
                            close_inspect = true;
                        }
                    });
                });
        }
        if close_inspect {
            self.inspect_entry = None;
        }

        let mut close_launch = false;
        let mut run_smoke_now = false;
        if let Some(entry) = &self.launch_modal_entry {
            Window::new(format!("Early Development Notice — {}", entry.display_name))
                .collapsible(false)
                .resizable(false)
                .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
                .fixed_size(Vec2::new(500.0, 0.0))
                .show(ctx, |ui| {
                    ui.label(
                        RichText::new(
                            "Nyxia is in Pre-Alpha bringup and cannot boot retail Xbox Series X|S titles yet.",
                        )
                        .size(13.5)
                        .strong()
                        .color(AMBER),
                    );
                    ui.add_space(6.0);
                    ui.label(
                        RichText::new(
                            "Console kernel HLE (nyxia-hle) and the D3D12 graphics bridge (nyxia-d3d12) are planned for Milestones 3–4. Today you can verify .szvd integrity and run the live Gantry Vulkan 1.3 compute shader smoke test.",
                        )
                        .size(12.0)
                        .color(TEXT_SECONDARY),
                    );
                    ui.add_space(12.0);
                    ui.horizontal(|ui| {
                        if ui
                            .add_enabled(
                                !self.smoke_running,
                                egui::Button::new(
                                    RichText::new("Run Gantry Vulkan Smoke Test")
                                        .color(EMERALD_SOFT)
                                        .strong(),
                                )
                                .fill(EMERALD_DARK_FILL)
                                .stroke(Stroke::new(1.0, EMERALD)),
                            )
                            .clicked()
                        {
                            run_smoke_now = true;
                            close_launch = true;
                        }
                        if ui.button("Close").clicked() {
                            close_launch = true;
                        }
                    });
                });
        }
        if run_smoke_now && !self.smoke_running {
            self.active_tab = Tab::Settings;
            self.smoke_running = true;
            self.jobs
                .start_smoke_async(Some(self.config.selected_device), true);
        }
        if close_launch {
            self.launch_modal_entry = None;
        }
    }
}

impl eframe::App for NyxiaApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.render_ui_in(ui);
    }
}

fn stat_card(ui: &mut Ui, label: &str, value: &str, sublabel: &str, highlight: bool) {
    let frame = if highlight {
        theme::accent_card_frame()
    } else {
        theme::card_frame()
    };
    frame
        .inner_margin(Margin::symmetric(13, 11))
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.spacing_mut().item_spacing.y = 3.0;
            ui.label(RichText::new(label).size(10.0).strong().color(TEXT_MUTED));
            ui.label(
                RichText::new(value)
                    .size(20.0)
                    .strong()
                    .color(if highlight {
                        EMERALD_BRIGHT
                    } else {
                        TEXT_PRIMARY
                    }),
            );
            ui.label(RichText::new(sublabel).size(11.0).color(TEXT_SECONDARY));
        });
}

fn render_job_progress_card(ui: &mut Ui, job: &ActiveJobState) {
    let frame = match &job.finished {
        Some(JobCompletion::Error(_)) => egui::Frame::NONE
            .fill(RED_DARK_FILL)
            .stroke(Stroke::new(1.0, RED))
            .corner_radius(CornerRadius::same(10))
            .inner_margin(Margin::same(14)),
        _ => theme::accent_card_frame(),
    };

    frame.show(ui, |ui| {
        ui.set_min_width(ui.available_width());

        ui.horizontal(|ui| {
            ui.label(
                RichText::new(job.kind.label())
                    .size(15.0)
                    .strong()
                    .color(TEXT_PRIMARY),
            );
            let (badge_label, bg, fg, border) = match &job.finished {
                None => ("RUNNING", EMERALD_DARK_FILL, EMERALD_BRIGHT, EMERALD),
                Some(JobCompletion::Success(_)) => {
                    ("COMPLETE", EMERALD_DARK_FILL, EMERALD_SOFT, EMERALD)
                }
                Some(JobCompletion::Cancelled) => ("CANCELLED", AMBER_DARK_FILL, AMBER, AMBER),
                Some(JobCompletion::Error(_)) => ("FAILED", RED_DARK_FILL, RED, RED),
            };
            theme::pill_badge(ui, badge_label, bg, fg, border);

            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(
                    RichText::new(&job.target_label)
                        .size(11.5)
                        .color(TEXT_SECONDARY),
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
                    .fill(EMERALD)
                    .animate(false),
            );
            ui.label(
                RichText::new(format!("{pct:5.1}%"))
                    .size(14.5)
                    .strong()
                    .color(EMERALD_BRIGHT),
            );
        });

        ui.add_space(10.0);

        ui.columns(4, |cols| {
            stat_card(
                &mut cols[0],
                "PROCESSED",
                &library::format_iec_bytes(job.snapshot.bytes_done),
                &format!("of {}", library::format_iec_bytes(job.snapshot.bytes_total)),
                false,
            );
            stat_card(
                &mut cols[1],
                "THROUGHPUT",
                &format!("{:.1} MB/s", job.mb_per_sec),
                "Multi-threaded pipeline",
                false,
            );
            stat_card(
                &mut cols[2],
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
                .color(TEXT_SECONDARY),
        );
    });
}
