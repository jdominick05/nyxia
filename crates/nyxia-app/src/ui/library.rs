use std::path::{Path, PathBuf};

use egui::{
    CornerRadius, Margin, ProgressBar, RichText, ScrollArea, Stroke, TextureOptions, Ui, Vec2,
};

use super::NyxiaApp;
use super::widgets::{
    accent_button, danger_button, stat_card, status_pill, text_input_with_menu, toggle_pill_button,
};
use crate::artwork::{self, DecodedArt};
use crate::config::LibraryViewMode;
use crate::jobs::ActiveJobState;
use crate::library::{
    self, EntryKind, LibraryEntry, LibraryKindFilter, VerifyStatus, format_count, format_iec_bytes,
};
use crate::theme::{self, ThemePalette};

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

    pub(super) fn render_library_tab(&mut self, ui: &mut Ui, palette: &ThemePalette) {
        ui.horizontal(|ui| {
            ui.vertical(|ui| {
                ui.spacing_mut().item_spacing.y = 2.0;
                ui.label(
                    RichText::new("Game library")
                        .size(22.0)
                        .strong()
                        .color(palette.text_primary),
                );
                ui.label(
                    RichText::new(
                        "Portable .szvd archives, delta overlays, and loose title folders",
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
                if ui.add(accent_button("Run D3D12 demo", palette)).clicked() && !self.deterministic
                {
                    self.start_homebrew_demo();
                }
                if ui
                    .add(accent_button("Run 3D temporal demo", palette))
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
                .add(theme::animated_button("Add folder...", palette))
                .clicked()
            {
                self.pick_and_add_library_folder();
            }
            if ui
                .add(theme::animated_button("Add .szvd archive...", palette))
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
                    theme::animated_button("Fetch missing cover art", palette),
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
                            "Paste folder or .szvd path...",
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
                            RichText::new("Scanning library")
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
                                "Fetching cover art {} / {} — {}",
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
                            "Click \"Add folder...\" or \"Add .szvd archive...\", or drag and drop .szvd archives or folders into this window.",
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
                                                    "{} · {}",
                                                    format_count(entry.file_count, "file", "files"),
                                                    format_count(
                                                        entry.dir_count,
                                                        "folder",
                                                        "folders"
                                                    )
                                                )
                                            } else {
                                                format!(
                                                    "{} · {} ({} KiB)",
                                                    format_count(entry.file_count, "file", "files"),
                                                    format_count(
                                                        entry.chunk_count,
                                                        "chunk",
                                                        "chunks"
                                                    ),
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
                                                let overlay_prefix = if names.len() == 1 {
                                                    "Overlay"
                                                } else {
                                                    "Overlays"
                                                };
                                                ui.label(
                                                    RichText::new(format!(
                                                        "{overlay_prefix}: {}",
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
                                                                "Set art...",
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
                                                                    RichText::new("Fetch art")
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
                                                        "Fetch art",
                                                        palette,
                                                    ),
                                                )
                                                .clicked()
                                            {
                                                fetch_art_request = Some(idx);
                                            }
                                            if ui
                                                .add(theme::animated_small_button(
                                                    "Set art...",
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
}

pub(super) fn render_entry_kind_badge(ui: &mut Ui, entry: &LibraryEntry, palette: &ThemePalette) {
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

pub(super) fn render_entry_verify_badge(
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
