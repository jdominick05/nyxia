use std::path::{Path, PathBuf};

use egui::{
    Align, Color32, CornerRadius, Layout, Margin, Pos2, ProgressBar, Rect, ScrollArea, Stroke,
    TextureOptions, Ui, Vec2,
};

use super::NyxiaApp;
use super::widgets::{danger_button, primary_button, status_pill, text_input_with_menu};
use crate::artwork::{self, DecodedArt};
use crate::config::LibraryViewMode;
use crate::jobs::ActiveJobState;
use crate::library::{
    self, EntryKind, LibraryEntry, LibraryKindFilter, VerifyStatus, format_count, format_iec_bytes,
};
use crate::theme::{self, ThemePalette};

/// Reserved height for the pinned bottom status strip inside the Library tab.
const BOTTOM_STRIP_HEIGHT: f32 = 28.0;

impl NyxiaApp {
    pub(super) fn upload_art_texture(
        &mut self,
        ctx: &egui::Context,
        path: &Path,
        art: &DecodedArt,
    ) {
        let tex_name = format!("cover:{}", path.to_string_lossy());
        let handle = ctx.load_texture(tex_name, art.to_color_image(), TextureOptions::LINEAR);
        self.art_textures.insert(path.to_path_buf(), handle);
    }

    pub(super) fn rescan_library(&mut self) {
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

    pub(super) fn pick_and_add_library_folder(&mut self) {
        if self.deterministic {
            return;
        }
        if let Some(dir) = rfd::FileDialog::new()
            .set_title("Select title library folder")
            .pick_folder()
        {
            if !self.config.library_dirs.contains(&dir) {
                self.config.library_dirs.push(dir);
                self.persist_config();
                self.rescan_library();
            }
        }
    }

    pub(super) fn pick_and_add_szvd_file(&mut self) {
        if self.deterministic {
            return;
        }
        if let Some(file) = rfd::FileDialog::new()
            .set_title("Select .szvd archive")
            .add_filter(".szvd archive", &["szvd"])
            .pick_file()
        {
            if !self.config.library_files.contains(&file) {
                self.config.library_files.push(file);
                self.persist_config();
                self.rescan_library();
            }
        }
    }

    pub(super) fn pick_and_set_entry_art(&mut self, ctx: &egui::Context, entry: &LibraryEntry) {
        if self.deterministic {
            return;
        }
        if let Some(file) = rfd::FileDialog::new()
            .set_title(format!("Select cover art for {}", entry.display_name))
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
                    self.art_feedback = Some(format!("Failed to set cover art: {err}"));
                }
            }
        }
    }

    pub(super) fn trigger_fetch_art_for(&mut self, entries: Vec<LibraryEntry>) {
        if self.deterministic {
            return;
        }
        if !self.config.allow_online_art {
            self.art_feedback =
                Some("Online cover art fetch is disabled in Settings (Cover art).".to_string());
            return;
        }
        self.art_feedback = None;
        self.jobs.fetch_online_art_async(
            entries,
            self.art_cache_dir.clone(),
            self.config.steamgriddb_api_key.clone(),
        );
    }

    fn add_pasted_library_path(&mut self) {
        let trimmed = self.new_dir_input.trim();
        if trimmed.is_empty() {
            return;
        }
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

    pub(super) fn render_library_tab(&mut self, ui: &mut Ui, palette: &ThemePalette) {
        let total_count = self.library_entries.len();
        let total_logical: u64 = self.library_entries.iter().map(|e| e.logical_bytes).sum();
        let total_disk: u64 = self.library_entries.iter().map(|e| e.container_bytes).sum();
        let total_saved = total_logical.saturating_sub(total_disk);
        let saved_pct = if total_logical > 0 {
            (total_saved as f64 / total_logical as f64) * 100.0
        } else {
            0.0
        };

        // ------------------------------------------------------------------
        // Zone 1 — Single Unified 44px Top Toolbar + 1px bottom hairline
        // ------------------------------------------------------------------
        let mut toolbar_add_folder = false;
        let mut toolbar_add_szvd = false;
        let mut toolbar_add_pasted = false;
        let mut toolbar_fetch_missing = false;
        let mut toolbar_run_d3d12 = false;
        let mut toolbar_run_3d = false;
        let mut toolbar_rescan = false;

        let missing_art_count = self
            .library_entries
            .iter()
            .filter(|e| !self.art_textures.contains_key(&e.path))
            .count();
        let art_fetching = self.jobs.is_art_fetching();

        ui.allocate_ui_with_layout(
            Vec2::new(ui.available_width(), 36.0),
            Layout::left_to_right(Align::Center),
            |ui| {
                ui.spacing_mut().item_spacing.x = 8.0;

                // Left cluster: search + kind filter + view switch
                text_input_with_menu(
                    ui,
                    palette,
                    &mut self.search_query,
                    200.0,
                    "Search library...",
                    false,
                );

                theme::segmented_frame(palette).show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 2.0;
                        for kind in [
                            LibraryKindFilter::All,
                            LibraryKindFilter::SzvdOnly,
                            LibraryKindFilter::LooseOnly,
                        ] {
                            let selected = self.kind_filter == kind;
                            let rt = if selected {
                                theme::text_caption(kind.label()).strong()
                            } else {
                                theme::text_caption(kind.label())
                            };
                            if ui
                                .add(
                                    theme::animated_segment_button(rt, selected, palette)
                                        .min_size(Vec2::new(40.0, 24.0)),
                                )
                                .clicked()
                            {
                                self.kind_filter = kind;
                            }
                        }
                    });
                });

                theme::segmented_frame(palette).show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 2.0;
                        for (view_mode, label) in [
                            (LibraryViewMode::Grid, "Grid"),
                            (LibraryViewMode::List, "List"),
                        ] {
                            let selected = self.config.library_view == view_mode;
                            let rt = if selected {
                                theme::text_caption(label).strong()
                            } else {
                                theme::text_caption(label)
                            };
                            if ui
                                .add(
                                    theme::animated_segment_button(rt, selected, palette)
                                        .min_size(Vec2::new(42.0, 24.0)),
                                )
                                .clicked()
                                && self.config.library_view != view_mode
                            {
                                self.config.library_view = view_mode;
                                if !self.deterministic {
                                    self.persist_config();
                                }
                            }
                        }
                    });
                });

                // Right cluster: + Add menu, Demos menu, Rescan, running status pill
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;

                    if ui
                        .add_enabled(
                            !self.library_scanning,
                            theme::animated_button("Rescan", palette),
                        )
                        .clicked()
                    {
                        toolbar_rescan = true;
                    }

                    let demos_resp = ui.add(theme::animated_button("Demos", palette));
                    egui::Popup::menu(&demos_resp).show(|ui| {
                        ui.set_min_width(180.0);
                        if ui
                            .add(
                                theme::animated_ghost_button("Run D3D12 demo", palette)
                                    .min_size(Vec2::new(176.0, 26.0)),
                            )
                            .clicked()
                        {
                            toolbar_run_d3d12 = true;
                            ui.close();
                        }
                        if ui
                            .add(
                                theme::animated_ghost_button("Run 3D temporal demo", palette)
                                    .min_size(Vec2::new(176.0, 26.0)),
                            )
                            .clicked()
                        {
                            toolbar_run_3d = true;
                            ui.close();
                        }
                    });

                    let add_resp = ui.add(theme::animated_button("+ Add", palette));
                    egui::Popup::menu(&add_resp)
                        .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
                        .show(|ui| {
                            ui.set_min_width(250.0);
                            if ui
                                .add(
                                    theme::animated_ghost_button("Add folder...", palette)
                                        .min_size(Vec2::new(244.0, 26.0)),
                                )
                                .clicked()
                            {
                                toolbar_add_folder = true;
                                ui.close();
                            }
                            if ui
                                .add(
                                    theme::animated_ghost_button("Add .szvd archive...", palette)
                                        .min_size(Vec2::new(244.0, 26.0)),
                                )
                                .clicked()
                            {
                                toolbar_add_szvd = true;
                                ui.close();
                            }

                            ui.add_space(4.0);
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 6.0;
                                let edit_resp = text_input_with_menu(
                                    ui,
                                    palette,
                                    &mut self.new_dir_input,
                                    186.0,
                                    "Paste folder or .szvd path...",
                                    false,
                                );
                                let submit_enter = edit_resp.lost_focus()
                                    && ui.input(|i| i.key_pressed(egui::Key::Enter));
                                if submit_enter
                                    || ui
                                        .add(theme::animated_small_button("Add", palette))
                                        .clicked()
                                {
                                    toolbar_add_pasted = true;
                                    ui.close();
                                }
                            });

                            ui.separator();

                            if ui
                                .add_enabled(
                                    !art_fetching && missing_art_count > 0,
                                    theme::animated_ghost_button(
                                        "Fetch missing cover art",
                                        palette,
                                    )
                                    .min_size(Vec2::new(244.0, 26.0)),
                                )
                                .clicked()
                            {
                                toolbar_fetch_missing = true;
                                ui.close();
                            }
                        });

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
            },
        );

        ui.add_space(7.0);
        paint_horizontal_hairline(ui, palette.border_hairline);
        ui.add_space(10.0);

        if toolbar_add_folder {
            self.pick_and_add_library_folder();
        }
        if toolbar_add_szvd {
            self.pick_and_add_szvd_file();
        }
        if toolbar_add_pasted {
            self.add_pasted_library_path();
        }
        if toolbar_fetch_missing {
            let targets: Vec<LibraryEntry> = self
                .library_entries
                .iter()
                .filter(|e| !self.art_textures.contains_key(&e.path))
                .cloned()
                .collect();
            self.trigger_fetch_art_for(targets);
        }
        if toolbar_run_d3d12 && !self.deterministic {
            self.start_homebrew_demo();
        }
        if toolbar_run_3d && !self.deterministic {
            self.start_homebrew_3d_demo();
        }
        if toolbar_rescan {
            self.rescan_library();
        }

        // Filter entries before rendering header so counts stay accurate.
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

        // ------------------------------------------------------------------
        // Zone 2 — Clean 26px Header Line + Conditional Activity Banners
        // ------------------------------------------------------------------
        ui.allocate_ui_with_layout(
            Vec2::new(ui.available_width(), 24.0),
            Layout::left_to_right(Align::Center),
            |ui| {
                ui.spacing_mut().item_spacing.x = 8.0;
                ui.label(theme::text_section_title("Library").color(palette.text_primary));
                let count_text = if matching_indices.len() == total_count {
                    format_count(total_count as u64, "title", "titles")
                } else {
                    format!(
                        "{} of {}",
                        matching_indices.len(),
                        format_count(total_count as u64, "title", "titles")
                    )
                };
                ui.label(theme::text_caption(count_text).color(palette.text_muted));
            },
        );

        ui.add_space(6.0);

        // Conditional live library scan progress banner
        if let Some(scan) = &self.jobs.active_scan {
            let frac = scan.fraction();
            theme::accent_card_frame(palette)
                .inner_margin(Margin::symmetric(12, 7))
                .show(ui, |ui| {
                    ui.set_min_width(ui.available_width());
                    ui.horizontal(|ui| {
                        ui.label(
                            theme::text_caption("Scanning library")
                                .strong()
                                .color(palette.text_primary),
                        );
                        let bar_w = (ui.available_width() - 280.0).max(120.0);
                        ui.add(
                            ProgressBar::new(frac)
                                .desired_width(bar_w)
                                .desired_height(8.0)
                                .fill(palette.accent)
                                .animate(!self.deterministic),
                        );
                        ui.label(
                            theme::text_mono_caption(format!(
                                "{:4.0}% · {} found · {}",
                                frac * 100.0,
                                scan.progress.entries_found,
                                scan.progress.current_label
                            ))
                            .color(palette.text_secondary),
                        );
                    });
                });
            ui.add_space(6.0);
        }

        // Conditional online cover art fetch progress banner
        let mut cancel_art_fetch = false;
        if let Some(art) = &self.jobs.active_art_fetch {
            let frac = art.fraction();
            theme::accent_card_frame(palette)
                .inner_margin(Margin::symmetric(12, 7))
                .show(ui, |ui| {
                    ui.set_min_width(ui.available_width());
                    ui.horizontal(|ui| {
                        ui.label(
                            theme::text_caption(format!(
                                "Fetching cover art {} / {} — {}",
                                (art.done + 1).min(art.total),
                                art.total,
                                art.current_title
                            ))
                            .strong()
                            .color(palette.text_primary),
                        );
                        let bar_w = (ui.available_width() - 140.0).max(120.0);
                        ui.add(
                            ProgressBar::new(frac)
                                .desired_width(bar_w)
                                .desired_height(8.0)
                                .fill(palette.accent)
                                .animate(!self.deterministic),
                        );
                        ui.label(
                            theme::text_mono_caption(format!("{:4.0}%", frac * 100.0))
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
                .inner_margin(Margin::symmetric(12, 6))
                .show(ui, |ui| {
                    ui.set_min_width(ui.available_width());
                    ui.horizontal(|ui| {
                        ui.label(theme::text_caption(msg).color(palette.text_secondary));
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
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
                .inner_margin(Margin::symmetric(12, 7))
                .show(ui, |ui| {
                    ui.label(
                        theme::text_caption(self.scan_warnings[0].as_str())
                            .color(palette.badge_warn_fg),
                    );
                });
            ui.add_space(6.0);
        }

        // ------------------------------------------------------------------
        // Zone 3 — Poster-First Content Area (pinned above 28px bottom strip)
        // ------------------------------------------------------------------
        let mut verify_request: Option<usize> = None;
        let mut cancel_verify_request = false;
        let mut inspect_request: Option<usize> = None;
        let mut launch_request: Option<usize> = None;
        let mut fetch_art_request: Option<usize> = None;
        let mut set_art_request: Option<usize> = None;
        let mut empty_add_folder = false;
        let mut empty_add_szvd = false;
        let mut empty_clear_filters = false;
        let job_running = self.jobs.is_job_running();

        let content_h = (ui.available_height() - BOTTOM_STRIP_HEIGHT - 8.0).max(140.0);
        ui.allocate_ui(Vec2::new(ui.available_width(), content_h), |ui| {
            if matching_indices.is_empty() {
                render_empty_library_state(
                    ui,
                    palette,
                    total_count > 0,
                    &mut empty_add_folder,
                    &mut empty_add_szvd,
                    &mut empty_clear_filters,
                );
            } else {
                ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .show(ui, |ui| match self.config.library_view {
                        LibraryViewMode::Grid => {
                            let cols = ((ui.available_width() + 14.0) / 205.0)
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
                                                    && job.library_entry_path.as_ref()
                                                        == Some(&entry.path)
                                            });
                                        let cover_tex = self.art_textures.get(&entry.path);
                                        let mut actions = CardActions::default();
                                        render_grid_card(
                                            col_ui,
                                            idx,
                                            entry,
                                            cover_tex,
                                            matching_verify_job,
                                            job_running,
                                            art_fetching,
                                            self.deterministic,
                                            palette,
                                            &mut actions,
                                        );
                                        actions.apply(
                                            idx,
                                            &mut launch_request,
                                            &mut inspect_request,
                                            &mut verify_request,
                                            &mut cancel_verify_request,
                                            &mut fetch_art_request,
                                            &mut set_art_request,
                                        );
                                    }
                                });
                                ui.add_space(10.0);
                            }
                        }
                        LibraryViewMode::List => {
                            for idx in matching_indices {
                                let entry = &self.library_entries[idx];
                                let matching_verify_job =
                                    self.jobs.active_job.as_ref().filter(|job| {
                                        job.finished.is_none()
                                            && job.library_entry_path.as_ref() == Some(&entry.path)
                                    });
                                let cover_tex = self.art_textures.get(&entry.path);
                                let mut actions = CardActions::default();
                                render_list_row(
                                    ui,
                                    idx,
                                    entry,
                                    cover_tex,
                                    matching_verify_job,
                                    job_running,
                                    art_fetching,
                                    self.deterministic,
                                    palette,
                                    &mut actions,
                                );
                                actions.apply(
                                    idx,
                                    &mut launch_request,
                                    &mut inspect_request,
                                    &mut verify_request,
                                    &mut cancel_verify_request,
                                    &mut fetch_art_request,
                                    &mut set_art_request,
                                );
                                ui.add_space(7.0);
                            }
                        }
                    });
            }
        });

        // ------------------------------------------------------------------
        // Zone 4 — Slim 28px Bottom Status Strip
        // ------------------------------------------------------------------
        ui.add_space(4.0);
        paint_horizontal_hairline(ui, palette.border_hairline);
        ui.allocate_ui_with_layout(
            Vec2::new(ui.available_width(), BOTTOM_STRIP_HEIGHT),
            Layout::left_to_right(Align::Center),
            |ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                ui.label(
                    theme::text_mono_caption(format_count(total_count as u64, "title", "titles"))
                        .color(palette.text_secondary),
                );
                ui.label(theme::text_caption("·").color(palette.text_muted));
                ui.label(
                    theme::text_mono_caption(format!("{} on disk", format_iec_bytes(total_disk)))
                        .color(palette.text_secondary),
                );
                if saved_pct > 0.05 {
                    let mut job = egui::text::LayoutJob::default();
                    let mono_font = egui::FontId::monospace(theme::FONT_SIZE_MONO_CAPTION);
                    job.append(
                        "(",
                        0.0,
                        egui::TextFormat::simple(mono_font.clone(), palette.text_muted),
                    );
                    job.append(
                        &format!("{saved_pct:.1}% saved"),
                        0.0,
                        egui::TextFormat::simple(mono_font.clone(), palette.accent_bright),
                    );
                    job.append(
                        &format!(" from {})", format_iec_bytes(total_logical)),
                        0.0,
                        egui::TextFormat::simple(mono_font, palette.text_muted),
                    );
                    ui.label(job);
                }

                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;
                    ui.label(
                        theme::text_caption("Gantry VkHost · Vulkan 1.3").color(palette.text_muted),
                    );
                    let (dot_rect, _) =
                        ui.allocate_exact_size(Vec2::splat(6.0), egui::Sense::hover());
                    ui.painter()
                        .circle_filled(dot_rect.center(), 2.8, palette.accent);
                });
            },
        );

        // Apply deferred actions cleanly outside borrows.
        if empty_add_folder {
            self.pick_and_add_library_folder();
        }
        if empty_add_szvd {
            self.pick_and_add_szvd_file();
        }
        if empty_clear_filters {
            self.search_query.clear();
            self.kind_filter = LibraryKindFilter::All;
        }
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
}

#[derive(Default)]
struct CardActions {
    launch: bool,
    inspect: bool,
    verify: bool,
    cancel_verify: bool,
    fetch_art: bool,
    set_art: bool,
}

impl CardActions {
    #[allow(clippy::too_many_arguments)]
    fn apply(
        self,
        idx: usize,
        launch_req: &mut Option<usize>,
        inspect_req: &mut Option<usize>,
        verify_req: &mut Option<usize>,
        cancel_verify_req: &mut bool,
        fetch_art_req: &mut Option<usize>,
        set_art_req: &mut Option<usize>,
    ) {
        if self.launch {
            *launch_req = Some(idx);
        }
        if self.inspect {
            *inspect_req = Some(idx);
        }
        if self.verify {
            *verify_req = Some(idx);
        }
        if self.cancel_verify {
            *cancel_verify_req = true;
        }
        if self.fetch_art {
            *fetch_art_req = Some(idx);
        }
        if self.set_art {
            *set_art_req = Some(idx);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn render_grid_card(
    col_ui: &mut Ui,
    idx: usize,
    entry: &LibraryEntry,
    cover_tex: Option<&egui::TextureHandle>,
    matching_verify_job: Option<&ActiveJobState>,
    job_running: bool,
    art_fetching: bool,
    deterministic: bool,
    palette: &ThemePalette,
    actions: &mut CardActions,
) {
    let card_bg_idx = col_ui.painter().add(egui::Shape::Noop);
    let card_resp = egui::Frame::NONE
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::same(10))
        .show(col_ui, |ui| {
            ui.set_min_width(ui.available_width());
            let poster_w = ui.available_width().max(150.0);
            let poster_h = (poster_w * 1.42).clamp(210.0, 290.0);
            let (cover_rect, _) =
                ui.allocate_exact_size(Vec2::new(poster_w, poster_h), egui::Sense::hover());
            if let Some(tex) = cover_tex {
                artwork::paint_cover_texture(ui, cover_rect, tex, palette);
            } else {
                artwork::paint_procedural_cover(ui, cover_rect, entry, palette);
            }

            // Inline bottom verification progress overlay anchored cleanly to poster bottom.
            if let Some(job) = matching_verify_job {
                paint_poster_verify_overlay(ui, cover_rect, job, palette);
            }

            ui.add_space(8.0);
            ui.add(
                egui::Label::new(
                    theme::text_body(&entry.display_name)
                        .strong()
                        .color(palette.text_primary),
                )
                .truncate(),
            );

            ui.add_space(2.0);

            // Calm 1-line metadata row: status dot + container size · .szvd/Loose (+ compact savings)
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 5.0;
                let dot_color = entry_status_dot_color(entry, matching_verify_job, palette);
                let (dot_rect, _) = ui.allocate_exact_size(Vec2::splat(6.0), egui::Sense::hover());
                ui.painter()
                    .circle_filled(dot_rect.center(), 2.8, dot_color);

                let kind_short = entry_kind_short(entry.kind);
                let saved = entry.space_saved_pct();
                if matching_verify_job.is_some() {
                    ui.add(
                        egui::Label::new(
                            theme::text_mono_caption(format!(
                                "{} · {}",
                                format_iec_bytes(entry.container_bytes),
                                kind_short
                            ))
                            .color(palette.text_secondary),
                        )
                        .truncate(),
                    );
                } else if saved > 1.0 && poster_w >= 175.0 {
                    ui.label(
                        theme::text_mono_caption(format!(
                            "{} · {}",
                            format_iec_bytes(entry.container_bytes),
                            kind_short
                        ))
                        .color(palette.text_secondary),
                    );
                    ui.add(
                        egui::Label::new(
                            theme::text_mono_caption(format!("· -{saved:.0}%"))
                                .color(palette.accent_bright),
                        )
                        .truncate(),
                    );
                } else {
                    ui.add(
                        egui::Label::new(
                            theme::text_mono_caption(format!(
                                "{} · {}",
                                format_iec_bytes(entry.container_bytes),
                                kind_short
                            ))
                            .color(palette.text_secondary),
                        )
                        .truncate(),
                    );
                }
            });

            ui.add_space(8.0);

            // Single Primary CTA (Launch) + compact 3-dot overflow button
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                let overflow_w = 30.0;
                let launch_w = (ui.available_width() - overflow_w - 6.0).max(88.0);
                if paint_launch_button(ui, palette, Vec2::new(launch_w, 28.0), deterministic)
                    .clicked()
                {
                    actions.launch = true;
                }
                let overflow_resp = paint_overflow_dots_button(
                    ui,
                    palette,
                    Vec2::new(overflow_w, 28.0),
                    deterministic,
                );
                render_entry_overflow_menu(
                    &overflow_resp,
                    entry,
                    matching_verify_job.is_some(),
                    job_running,
                    art_fetching,
                    palette,
                    actions,
                );
            });
        })
        .response;

    let card_hovered = col_ui.rect_contains_pointer(card_resp.rect);
    let card_t = if deterministic {
        0.0
    } else {
        col_ui.ctx().animate_bool_with_time(
            col_ui.make_persistent_id(("grid_card", idx)),
            card_hovered,
            0.14,
        )
    };
    let border_col = palette.border_subtle.lerp_to_gamma(palette.accent, card_t);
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

fn paint_poster_verify_overlay(
    ui: &mut Ui,
    cover_rect: Rect,
    job: &ActiveJobState,
    palette: &ThemePalette,
) {
    let cp = palette.for_dark_overlay();
    let strip_h = 30.0;
    let strip_rect = Rect::from_min_max(
        Pos2::new(cover_rect.left() + 1.0, cover_rect.bottom() - strip_h - 1.0),
        Pos2::new(cover_rect.right() - 1.0, cover_rect.bottom() - 1.0),
    );
    let painter = ui.painter_at(cover_rect);
    painter.rect_filled(
        strip_rect,
        CornerRadius {
            nw: 0,
            ne: 0,
            sw: 7,
            se: 7,
        },
        cp.bg_canvas.gamma_multiply(0.94),
    );
    painter.line_segment(
        [
            Pos2::new(strip_rect.left(), strip_rect.top()),
            Pos2::new(strip_rect.right(), strip_rect.top()),
        ],
        Stroke::new(1.0, cp.border_subtle),
    );

    let frac = job.progress_fraction().clamp(0.0, 1.0);
    let pct = frac * 100.0;
    let pad_x = 8.0;
    let text_y = strip_rect.top() + 10.0;

    // Status dot + "Verifying 64.1%" on left.
    painter.circle_filled(
        Pos2::new(strip_rect.left() + pad_x + 2.5, text_y),
        2.5,
        cp.accent_bright,
    );
    let left_galley = egui::WidgetText::from(
        theme::text_mono_caption(format!("Verifying {pct:.1}%"))
            .strong()
            .color(cp.text_primary),
    )
    .into_galley(
        ui,
        Some(egui::TextWrapMode::Extend),
        f32::INFINITY,
        egui::TextStyle::Monospace,
    );
    painter.galley(
        Pos2::new(
            strip_rect.left() + pad_x + 9.0,
            text_y - left_galley.size().y * 0.5,
        ),
        left_galley,
        cp.text_primary,
    );

    // Throughput on right.
    let speed_galley = egui::WidgetText::from(
        theme::text_mono_caption(format!("{:.0} MB/s", job.mb_per_sec)).color(cp.text_secondary),
    )
    .into_galley(
        ui,
        Some(egui::TextWrapMode::Extend),
        f32::INFINITY,
        egui::TextStyle::Monospace,
    );
    painter.galley(
        Pos2::new(
            strip_rect.right() - pad_x - speed_galley.size().x,
            text_y - speed_galley.size().y * 0.5,
        ),
        speed_galley,
        cp.text_secondary,
    );

    // Slim 3.5px progress bar track + fill.
    let track_rect = Rect::from_min_max(
        Pos2::new(strip_rect.left() + pad_x, strip_rect.bottom() - 8.5),
        Pos2::new(strip_rect.right() - pad_x, strip_rect.bottom() - 5.0),
    );
    painter.rect_filled(track_rect, CornerRadius::same(2), cp.bg_card_elevated);
    let fill_w = (track_rect.width() * frac).max(if frac > 0.0 { 3.0 } else { 0.0 });
    if fill_w > 0.0 {
        let fill_rect = Rect::from_min_size(track_rect.min, Vec2::new(fill_w, track_rect.height()));
        painter.rect_filled(fill_rect, CornerRadius::same(2), cp.accent_bright);
    }
}

#[allow(clippy::too_many_arguments)]
fn render_list_row(
    ui: &mut Ui,
    _idx: usize,
    entry: &LibraryEntry,
    cover_tex: Option<&egui::TextureHandle>,
    matching_verify_job: Option<&ActiveJobState>,
    job_running: bool,
    art_fetching: bool,
    deterministic: bool,
    palette: &ThemePalette,
    actions: &mut CardActions,
) {
    theme::card_frame(palette)
        .inner_margin(Margin::symmetric(12, 10))
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 12.0;

                // Left: crisp 2:3 portrait poster (56x84)
                let (cover_rect, _) =
                    ui.allocate_exact_size(Vec2::new(56.0, 84.0), egui::Sense::hover());
                if let Some(tex) = cover_tex {
                    artwork::paint_cover_texture(ui, cover_rect, tex, palette);
                } else {
                    artwork::paint_procedural_cover(ui, cover_rect, entry, palette);
                }

                // Middle + Right columns
                ui.vertical(|ui| {
                    ui.set_min_width(ui.available_width());
                    ui.spacing_mut().item_spacing.y = 5.0;

                    // Line 1: Bold title + quiet kind tag + compact verify indicator + right actions
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 7.0;
                        ui.label(
                            theme::text_section_title(&entry.display_name)
                                .color(palette.text_primary),
                        );
                        render_quiet_kind_tag(ui, entry.kind, palette);
                        render_compact_verify_indicator(ui, entry, matching_verify_job, palette);

                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            ui.spacing_mut().item_spacing.x = 6.0;

                            let overflow_resp = paint_overflow_dots_button(
                                ui,
                                palette,
                                Vec2::new(30.0, 26.0),
                                deterministic,
                            );
                            render_entry_overflow_menu(
                                &overflow_resp,
                                entry,
                                matching_verify_job.is_some(),
                                job_running,
                                art_fetching,
                                palette,
                                actions,
                            );

                            if ui.add(theme::animated_button("Inspect", palette)).clicked() {
                                actions.inspect = true;
                            }

                            if matching_verify_job.is_some()
                                && ui.add(danger_button("Cancel", palette)).clicked()
                            {
                                actions.cancel_verify = true;
                            }

                            if paint_launch_button(
                                ui,
                                palette,
                                Vec2::new(86.0, 26.0),
                                deterministic,
                            )
                            .clicked()
                            {
                                actions.launch = true;
                            }
                        });
                    });

                    // Line 2: Clean metadata (NO misleading static disk-ratio bar)
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing.x = 6.0;
                        let file_label = if entry.file_count == 1 {
                            "1 file".to_string()
                        } else {
                            format!("{} files", format_thousands(entry.file_count))
                        };
                        ui.label(theme::text_caption(file_label).color(palette.text_secondary));
                        ui.label(theme::text_caption("·").color(palette.text_muted));
                        ui.label(
                            theme::text_mono_value(format!(
                                "{} on disk",
                                format_iec_bytes(entry.container_bytes)
                            ))
                            .color(palette.text_secondary),
                        );

                        let saved = entry.space_saved_pct();
                        if saved > 0.05 {
                            ui.label(theme::text_caption("·").color(palette.text_muted));
                            ui.label(
                                theme::text_mono_value(format!("{saved:.1}% saved"))
                                    .strong()
                                    .color(palette.accent_bright),
                            );
                        }

                        if !entry.delta_overlays.is_empty() {
                            ui.label(theme::text_caption("·").color(palette.text_muted));
                            let n = entry.delta_overlays.len();
                            let overlay_label = if n == 1 {
                                "+1 overlay".to_string()
                            } else {
                                format!("+{n} overlays")
                            };
                            ui.label(
                                theme::text_caption(overlay_label)
                                    .strong()
                                    .color(palette.accent_bright),
                            );
                        }
                    });

                    // Line 3: Quiet muted monospace path OR live verification progress bar
                    if let Some(job) = matching_verify_job {
                        let frac = job.progress_fraction();
                        let pct = frac * 100.0;
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            ui.spacing_mut().item_spacing.x = 8.0;
                            ui.label(
                                theme::text_mono_caption(format!(
                                    "{} / {} · {:.0} MB/s · ETA {}",
                                    format_iec_bytes(job.snapshot.bytes_done),
                                    format_iec_bytes(job.snapshot.bytes_total),
                                    job.mb_per_sec,
                                    job.eta_text
                                ))
                                .color(palette.text_secondary),
                            );
                            ui.label(
                                theme::text_mono_caption(format!("{pct:5.1}%"))
                                    .strong()
                                    .color(palette.accent_bright),
                            );
                            let bar_w = ui.available_width().max(80.0);
                            ui.add(
                                ProgressBar::new(frac)
                                    .desired_width(bar_w)
                                    .desired_height(8.0)
                                    .fill(palette.accent)
                                    .animate(false),
                            );
                        });
                    } else {
                        ui.add(
                            egui::Label::new(
                                theme::text_mono_caption(entry.path.display().to_string())
                                    .color(palette.text_muted),
                            )
                            .truncate(),
                        );
                    }
                });
            });
        });
}

fn render_entry_overflow_menu(
    button_resp: &egui::Response,
    entry: &LibraryEntry,
    is_verifying: bool,
    job_running: bool,
    art_fetching: bool,
    palette: &ThemePalette,
    actions: &mut CardActions,
) {
    egui::Popup::menu(button_resp).show(|ui| {
        ui.set_min_width(172.0);
        let inspect_label = if entry.kind == EntryKind::LooseDir {
            "Inspect folder"
        } else {
            "Inspect archive"
        };
        if ui
            .add(
                theme::animated_ghost_button(inspect_label, palette)
                    .min_size(Vec2::new(166.0, 26.0)),
            )
            .clicked()
        {
            actions.inspect = true;
            ui.close();
        }

        // Verify integrity is omitted completely for LooseDir (never a dead disabled button).
        if is_verifying {
            if ui
                .add(danger_button("Cancel verification", palette).min_size(Vec2::new(166.0, 26.0)))
                .clicked()
            {
                actions.cancel_verify = true;
                ui.close();
            }
        } else if entry.kind != EntryKind::LooseDir
            && ui
                .add_enabled(
                    !job_running,
                    theme::animated_ghost_button("Verify integrity", palette)
                        .min_size(Vec2::new(166.0, 26.0)),
                )
                .clicked()
        {
            actions.verify = true;
            ui.close();
        }

        ui.separator();

        if ui
            .add_enabled(
                !art_fetching,
                theme::animated_ghost_button("Fetch cover art", palette)
                    .min_size(Vec2::new(166.0, 26.0)),
            )
            .clicked()
        {
            actions.fetch_art = true;
            ui.close();
        }
        if ui
            .add(
                theme::animated_ghost_button("Set custom art...", palette)
                    .min_size(Vec2::new(166.0, 26.0)),
            )
            .clicked()
        {
            actions.set_art = true;
            ui.close();
        }
    });
}

fn render_empty_library_state(
    ui: &mut Ui,
    palette: &ThemePalette,
    has_unfiltered_entries: bool,
    add_folder: &mut bool,
    add_szvd: &mut bool,
    clear_filters: &mut bool,
) {
    theme::card_frame(palette)
        .inner_margin(Margin::symmetric(24, 36))
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.vertical_centered(|ui| {
                // Subtle procedural geometric hexagon emblem.
                let (icon_rect, _) =
                    ui.allocate_exact_size(Vec2::splat(44.0), egui::Sense::hover());
                let c = icon_rect.center();
                let r = 19.0;
                let dx = r * 0.866_025_4;
                let dy = r * 0.5;
                let hex = vec![
                    Pos2::new(c.x, c.y - r),
                    Pos2::new(c.x + dx, c.y - dy),
                    Pos2::new(c.x + dx, c.y + dy),
                    Pos2::new(c.x, c.y + r),
                    Pos2::new(c.x - dx, c.y + dy),
                    Pos2::new(c.x - dx, c.y - dy),
                ];
                ui.painter().add(egui::Shape::convex_polygon(
                    hex,
                    palette.bg_inset,
                    Stroke::new(1.2, palette.border_subtle),
                ));
                ui.painter().circle_stroke(
                    c,
                    6.0,
                    Stroke::new(1.2, palette.accent.gamma_multiply(0.75)),
                );

                ui.add_space(10.0);
                let headline = if has_unfiltered_entries {
                    "No matching titles"
                } else {
                    "Your library is empty"
                };
                ui.label(theme::text_section_title(headline).color(palette.text_primary));
                ui.add_space(4.0);
                let subtitle = if has_unfiltered_entries {
                    "Adjust your search query or kind filter to see all registered titles."
                } else {
                    "Add a title folder or .szvd archive, or drag and drop items directly into this window."
                };
                ui.label(theme::text_caption(subtitle).color(palette.text_muted));

                ui.add_space(14.0);
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 8.0;
                    if has_unfiltered_entries {
                        if ui
                            .add(theme::animated_button("Clear filter", palette))
                            .clicked()
                        {
                            *clear_filters = true;
                        }
                    } else {
                        if ui.add(primary_button("Add folder...", palette)).clicked() {
                            *add_folder = true;
                        }
                        if ui
                            .add(theme::animated_button("Add .szvd archive...", palette))
                            .clicked()
                        {
                            *add_szvd = true;
                        }
                    }
                });
            });
        });
}

fn paint_launch_button(
    ui: &mut Ui,
    palette: &ThemePalette,
    size: Vec2,
    deterministic: bool,
) -> egui::Response {
    let (rect, mut resp) = ui.allocate_exact_size(size, egui::Sense::click());
    if ui.is_rect_visible(rect) {
        let hovered = resp.hovered();
        let pressed = resp.is_pointer_button_down_on();
        let t = if deterministic {
            0.0
        } else {
            ui.ctx().animate_bool_with_time(resp.id, hovered, 0.14)
        };
        let fill = if pressed {
            palette.accent.lerp_to_gamma(palette.bg_canvas, 0.16)
        } else {
            palette.accent.lerp_to_gamma(palette.accent_hover, t)
        };
        let fg = palette.accent_text;

        let painter = ui.painter();
        painter.rect_filled(rect, CornerRadius::same(7), fill);

        let galley = egui::WidgetText::from(theme::text_button("Launch").strong().color(fg))
            .into_galley(
                ui,
                Some(egui::TextWrapMode::Extend),
                f32::INFINITY,
                egui::TextStyle::Button,
            );
        let tri_w = 7.0;
        let gap = 6.0;
        let group_w = tri_w + gap + galley.size().x;
        let start_x = rect.center().x - group_w * 0.5;
        let cy = rect.center().y;
        let triangle = vec![
            Pos2::new(start_x, cy - 4.0),
            Pos2::new(start_x + tri_w, cy),
            Pos2::new(start_x, cy + 4.0),
        ];
        painter.add(egui::Shape::convex_polygon(triangle, fg, Stroke::NONE));
        painter.galley(
            Pos2::new(start_x + tri_w + gap, cy - galley.size().y * 0.5),
            galley,
            fg,
        );
    }
    if resp.hovered() {
        resp = resp.on_hover_cursor(egui::CursorIcon::PointingHand);
    }
    resp
}

fn paint_overflow_dots_button(
    ui: &mut Ui,
    palette: &ThemePalette,
    size: Vec2,
    deterministic: bool,
) -> egui::Response {
    let (rect, mut resp) = ui.allocate_exact_size(size, egui::Sense::click());
    if ui.is_rect_visible(rect) {
        let hovered = resp.hovered();
        let pressed = resp.is_pointer_button_down_on();
        let t = if deterministic {
            0.0
        } else {
            ui.ctx().animate_bool_with_time(resp.id, hovered, 0.14)
        };
        let fill = if pressed {
            palette.accent_soft_bg
        } else {
            palette.bg_card_elevated.lerp_to_gamma(palette.bg_hover, t)
        };
        let border = palette.border_subtle.lerp_to_gamma(palette.border, t);
        let dot_col = palette
            .text_secondary
            .lerp_to_gamma(palette.text_primary, t);

        let painter = ui.painter();
        painter.rect(
            rect,
            CornerRadius::same(7),
            fill,
            Stroke::new(1.0, border),
            egui::StrokeKind::Inside,
        );
        let c = rect.center();
        for dx in [-4.5_f32, 0.0, 4.5] {
            painter.circle_filled(Pos2::new(c.x + dx, c.y), 1.35, dot_col);
        }
    }
    if resp.hovered() {
        resp = resp.on_hover_cursor(egui::CursorIcon::PointingHand);
    }
    resp
}

fn paint_horizontal_hairline(ui: &mut Ui, color: Color32) {
    let (slot, _) =
        ui.allocate_exact_size(Vec2::new(ui.available_width(), 1.0), egui::Sense::hover());
    let y = slot.center().y;
    ui.painter().line_segment(
        [Pos2::new(slot.left(), y), Pos2::new(slot.right(), y)],
        Stroke::new(1.0, color),
    );
}

fn entry_kind_short(kind: EntryKind) -> &'static str {
    match kind {
        EntryKind::SzvdBase => ".szvd",
        EntryKind::SzvdDelta => "Delta",
        EntryKind::LooseDir => "Loose",
    }
}

fn entry_status_dot_color(
    entry: &LibraryEntry,
    matching_verify_job: Option<&ActiveJobState>,
    palette: &ThemePalette,
) -> Color32 {
    if matching_verify_job.is_some() {
        return palette.badge_warn_fg;
    }
    match &entry.verify_status {
        VerifyStatus::Verified { .. } => palette.accent,
        VerifyStatus::Verifying => palette.badge_warn_fg,
        VerifyStatus::Failed(_) => palette.danger,
        VerifyStatus::Unverified => match entry.kind {
            EntryKind::SzvdDelta => palette.badge_info_fg,
            EntryKind::SzvdBase | EntryKind::LooseDir => palette.text_muted,
        },
    }
}

fn render_quiet_kind_tag(ui: &mut Ui, kind: EntryKind, palette: &ThemePalette) {
    let (label, fill, fg, border) = match kind {
        EntryKind::SzvdBase => (
            ".szvd",
            palette.bg_inset,
            palette.text_secondary,
            palette.border_subtle,
        ),
        EntryKind::SzvdDelta => (
            "Delta",
            palette.badge_info_bg,
            palette.badge_info_fg,
            palette.badge_info_border,
        ),
        EntryKind::LooseDir => (
            "Loose",
            palette.bg_inset,
            palette.text_muted,
            palette.border_subtle,
        ),
    };
    egui::Frame::NONE
        .fill(fill)
        .stroke(Stroke::new(1.0, border))
        .corner_radius(CornerRadius::same(5))
        .inner_margin(Margin::symmetric(6, 1))
        .show(ui, |ui| {
            ui.label(theme::text_badge(label).color(fg));
        });
}

fn render_compact_verify_indicator(
    ui: &mut Ui,
    entry: &LibraryEntry,
    matching_verify_job: Option<&ActiveJobState>,
    palette: &ThemePalette,
) {
    match &entry.verify_status {
        VerifyStatus::Verified { .. } => {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                let (check_rect, _) =
                    ui.allocate_exact_size(Vec2::new(10.0, 12.0), egui::Sense::hover());
                let c = Pos2::new(check_rect.center().x, check_rect.center().y + 0.5);
                let stroke = Stroke::new(1.5, palette.accent_bright);
                ui.painter().line_segment(
                    [
                        Pos2::new(c.x - 3.5, c.y + 0.2),
                        Pos2::new(c.x - 1.0, c.y + 2.8),
                    ],
                    stroke,
                );
                ui.painter().line_segment(
                    [
                        Pos2::new(c.x - 1.0, c.y + 2.8),
                        Pos2::new(c.x + 3.8, c.y - 2.6),
                    ],
                    stroke,
                );
                ui.label(
                    theme::text_caption("Verified")
                        .strong()
                        .color(palette.accent_bright),
                );
            });
        }
        VerifyStatus::Verifying => {
            let pct = matching_verify_job.map_or(0.0, |j| j.progress_fraction() * 100.0);
            theme::pill_badge(
                ui,
                &format!("Verifying {pct:.1}%"),
                palette.badge_warn_bg,
                palette.badge_warn_fg,
                palette.badge_warn_border,
            );
        }
        VerifyStatus::Failed(_) => {
            theme::pill_badge(
                ui,
                "Verify failed",
                palette.badge_err_bg,
                palette.danger,
                palette.danger,
            );
        }
        VerifyStatus::Unverified => {}
    }
}

fn format_thousands(n: u64) -> String {
    let s = n.to_string();
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, &b) in bytes.iter().enumerate() {
        if i > 0 && (bytes.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(b as char);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::headless_png::{
        SHOWCASE_HEIGHT, SHOWCASE_WIDTH, encode_rgba_png, render_egui_closure_rgba,
    };
    use crate::theme::ThemeId;
    use crate::ui::Tab;

    #[test]
    fn formats_thousands_cleanly() {
        assert_eq!(format_thousands(0), "0");
        assert_eq!(format_thousands(284), "284");
        assert_eq!(format_thousands(1420), "1,420");
        assert_eq!(format_thousands(1_234_567), "1,234,567");
    }

    #[test]
    #[ignore = "Manual visual preview capture for Concept B Grid mode (dark + light)"]
    fn dump_library_grid_previews() {
        let out_dir = std::env::var_os("NYXIA_GRID_PREVIEW_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("target/visual-actual"));
        std::fs::create_dir_all(&out_dir).expect("create preview dir");

        for (filename, theme_id) in [
            ("after_library_grid_dark.png", ThemeId::EmeraldDark),
            ("after_library_grid_light.png", ThemeId::EmeraldLight),
        ] {
            let mut app = NyxiaApp::new_showcase(Tab::Library, theme_id);
            app.config.library_view = LibraryViewMode::Grid;
            let bg = app.palette().bg_canvas.to_array();
            let rgba = render_egui_closure_rgba(SHOWCASE_WIDTH, SHOWCASE_HEIGHT, bg, 0.0, |ctx| {
                app.render_ui(ctx);
            });
            let png = encode_rgba_png(SHOWCASE_WIDTH, SHOWCASE_HEIGHT, &rgba).expect("encode png");
            let path = out_dir.join(filename);
            std::fs::write(&path, png).expect("write grid preview png");
        }
    }
}
