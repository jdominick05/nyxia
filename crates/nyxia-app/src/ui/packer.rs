use std::path::PathBuf;

use egui::{RichText, Ui, Vec2};
use nyxia_vfs::SzvdOptions;

use super::widgets::{
    accent_button, danger_button, render_job_progress_card, text_input_with_menu,
    toggle_pill_button,
};
use super::{NyxiaApp, PackerMode};
use crate::theme::{self, ThemePalette};

impl NyxiaApp {
    pub(super) fn render_packer_tab(&mut self, ui: &mut Ui, palette: &ThemePalette) {
        ui.vertical(|ui| {
            ui.spacing_mut().item_spacing.y = 2.0;
            ui.label(
                RichText::new(".szvd archive & delta manager")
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
                        .add_filter(".szvd archive", &["szvd"])
                        .pick_file()
                {
                    *buf = file.display().to_string();
                }
            };
            let browse_save_szvd = |buf: &mut String, title: &str| {
                if !det
                    && let Some(file) = rfd::FileDialog::new()
                        .set_title(title)
                        .add_filter(".szvd archive", &["szvd"])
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
                        "Input folder",
                        &mut self.pack_input_dir,
                        "./dumped_title_folder",
                        "Browse...",
                    ) {
                        browse_dir(&mut self.pack_input_dir, "Select input title folder");
                    }
                    if packer_path_row(
                        ui,
                        palette,
                        "Output .szvd",
                        &mut self.pack_output_szvd,
                        "./library/title.szvd",
                        "Save as...",
                    ) {
                        browse_save_szvd(&mut self.pack_output_szvd, "Save output .szvd archive");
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
                        browse_open_szvd(&mut self.delta_base_szvd, "Select base .szvd archive");
                    }
                    if packer_path_row(
                        ui,
                        palette,
                        "Updated folder",
                        &mut self.delta_updated_dir,
                        "./updated_title_folder",
                        "Browse...",
                    ) {
                        browse_dir(&mut self.delta_updated_dir, "Select updated title folder");
                    }
                    if packer_path_row(
                        ui,
                        palette,
                        "Output delta .szvd",
                        &mut self.delta_output_szvd,
                        "./library/update_delta.szvd",
                        "Save as...",
                    ) {
                        browse_save_szvd(&mut self.delta_output_szvd, "Save delta .szvd overlay");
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
                        browse_open_szvd(
                            &mut self.verify_target_szvd,
                            "Select .szvd archive to verify",
                        );
                    }
                    if packer_path_row(
                        ui,
                        palette,
                        "Base .szvd (optional)",
                        &mut self.verify_base_szvd,
                        "Required only when verifying a delta overlay",
                        "Browse...",
                    ) {
                        browse_open_szvd(&mut self.verify_base_szvd, "Select base .szvd archive");
                    }
                }
            }

            ui.add_space(10.0);

            if self.packer_mode != PackerMode::Verify {
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new("Chunk size:").color(palette.text_secondary));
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
                    ui.label(RichText::new("Zstd level:").color(palette.text_secondary));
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
                ui.label(RichText::new("Worker threads:").color(palette.text_secondary));
                ui.add(
                    egui::DragValue::new(&mut self.packer_threads)
                        .range(1..=nyxia_vfs::MAX_THREADS)
                        .speed(0.25),
                );
                ui.add_space(14.0);
                if self.packer_mode != PackerMode::Verify {
                    ui.checkbox(&mut self.packer_align_4k, "Align physical chunks to 4 KiB")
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
                        PackerMode::Pack => "Start pack",
                        PackerMode::Delta => "Create delta",
                        PackerMode::Verify => "Start verify",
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
                        "Choose an input folder and output .szvd archive above, then click \"Start pack\" to stream, deduplicate, and compress chunks with live throughput and ETA.",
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
                    self.packer_validation_err = Some(
                        "Provide both an input folder and an output .szvd archive path."
                            .to_string(),
                    );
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
                        "Provide a base .szvd archive, an updated folder, and an output delta .szvd path."
                            .to_string(),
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
                        Some("Provide a target .szvd archive path to verify.".to_string());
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
