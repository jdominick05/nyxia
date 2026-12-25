use std::path::PathBuf;

use egui::{Align, Layout, Ui, Vec2};
use nyxia_vfs::SzvdOptions;

use super::widgets::{
    danger_button, primary_button, render_job_progress_card, text_input_with_menu,
};
use super::{NyxiaApp, PackerMode};
use crate::theme::{self, ThemePalette};

const PACKER_LABEL_COL_W: f32 = 142.0;

fn packer_mode_label(mode: PackerMode) -> &'static str {
    // Use crisp ASCII `->` because egui's bundled proportional font lacks the U+2192 arrow glyph.
    mode.label()
}

impl NyxiaApp {
    pub(super) fn render_packer_tab(&mut self, ui: &mut Ui, palette: &ThemePalette) {
        ui.vertical(|ui| {
            ui.spacing_mut().item_spacing.y = 2.0;
            ui.label(
                theme::text_page_title(".szvd archive & delta manager").color(palette.text_primary),
            );
            ui.label(
                theme::text_caption(
                    "Multi-threaded seekable Zstd compression, delta overlays, and BLAKE3 Merkle verification",
                )
                .color(palette.text_muted),
            );
        });

        ui.add_space(10.0);

        // Mode segmented strip
        ui.horizontal(|ui| {
            theme::segmented_frame(palette).show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 2.0;
                    for mode in [PackerMode::Pack, PackerMode::Delta, PackerMode::Verify] {
                        let selected = self.packer_mode == mode;
                        let label = packer_mode_label(mode);
                        let rt = if selected {
                            theme::text_body(label).strong()
                        } else {
                            theme::text_body(label)
                        };
                        if ui
                            .add(theme::animated_segment_button(rt, selected, palette))
                            .clicked()
                        {
                            self.packer_mode = mode;
                            self.packer_validation_err = None;
                        }
                    }
                });
            });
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

            let mut packer_opts_changed = false;
            if self.packer_mode != PackerMode::Verify {
                let is_pack = self.packer_mode == PackerMode::Pack;
                packer_labeled_row(ui, palette, "Chunk size", |ui| {
                    theme::segmented_frame(palette).show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 2.0;
                            for kib in [64u32, 128, 256] {
                                let active = self.packer_chunk_kib == kib;
                                let text = format!("{kib} KiB");
                                let rt = if active {
                                    theme::text_caption(text).strong()
                                } else {
                                    theme::text_caption(text)
                                };
                                if ui
                                    .add_enabled(
                                        is_pack,
                                        theme::animated_segment_button(rt, active, palette),
                                    )
                                    .clicked()
                                    && self.packer_chunk_kib != kib
                                {
                                    self.packer_chunk_kib = kib;
                                    packer_opts_changed = true;
                                }
                            }
                        });
                    });
                    if self.packer_mode == PackerMode::Delta {
                        ui.add_space(6.0);
                        ui.label(
                            theme::text_caption("Inherited from base .szvd")
                                .color(palette.text_muted),
                        );
                    }
                });

                ui.add_space(4.0);

                packer_labeled_row(ui, palette, "Zstd level", |ui| {
                    theme::segmented_frame(palette).show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 2.0;
                            for (label, lvl) in [("Fast 1", 1), ("Balanced 3", 3), ("Compact 6", 6)]
                            {
                                let active = self.packer_zstd_level == lvl;
                                let rt = if active {
                                    theme::text_caption(label).strong()
                                } else {
                                    theme::text_caption(label)
                                };
                                if ui
                                    .add(theme::animated_segment_button(rt, active, palette))
                                    .clicked()
                                    && self.packer_zstd_level != lvl
                                {
                                    self.packer_zstd_level = lvl;
                                    packer_opts_changed = true;
                                }
                            }
                        });
                    });
                    ui.add_space(8.0);
                    if ui
                        .add(egui::Slider::new(&mut self.packer_zstd_level, 1..=19))
                        .changed()
                    {
                        packer_opts_changed = true;
                    }
                });

                ui.add_space(4.0);
            }

            let mut start_clicked = false;
            let mut cancel_clicked = false;
            let start_label = match self.packer_mode {
                PackerMode::Pack => "Start pack",
                PackerMode::Delta => "Create delta",
                PackerMode::Verify => "Start verify",
            };
            let show_align = self.packer_mode != PackerMode::Verify;

            packer_labeled_row(ui, palette, "Worker threads", |ui| {
                if ui
                    .add(
                        egui::DragValue::new(&mut self.packer_threads)
                            .range(1..=nyxia_vfs::MAX_THREADS)
                            .speed(0.25),
                    )
                    .changed()
                {
                    packer_opts_changed = true;
                }
                if show_align {
                    ui.add_space(12.0);
                    if ui
                        .checkbox(
                            &mut self.packer_align_4k,
                            theme::text_body("Align physical chunks to 4 KiB"),
                        )
                        .on_hover_cursor(egui::CursorIcon::PointingHand)
                        .changed()
                    {
                        packer_opts_changed = true;
                    }
                }

                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if ui
                        .add_enabled(is_running, danger_button("Cancel", palette))
                        .clicked()
                    {
                        cancel_clicked = true;
                    }
                    if ui
                        .add_enabled(!is_running, primary_button(start_label, palette))
                        .clicked()
                    {
                        start_clicked = true;
                    }
                });
            });

            if packer_opts_changed && !self.deterministic {
                self.persist_config();
            }

            if cancel_clicked {
                self.jobs.cancel_active();
            }
            if start_clicked {
                self.start_packer_job();
            }

            if let Some(err) = &self.packer_validation_err {
                ui.add_space(6.0);
                ui.label(theme::text_caption(err).color(palette.danger));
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
                    theme::text_section_title("No active operation").color(palette.text_primary),
                );
                ui.label(
                    theme::text_caption(
                        "Choose an input folder and output .szvd archive above, then click \"Start pack\" to stream, deduplicate, and compress chunks with live throughput and ETA.",
                    )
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

fn packer_labeled_row(
    ui: &mut Ui,
    palette: &ThemePalette,
    label: &str,
    content: impl FnOnce(&mut Ui),
) {
    ui.horizontal(|ui| {
        ui.allocate_ui_with_layout(
            Vec2::new(PACKER_LABEL_COL_W, 26.0),
            Layout::left_to_right(Align::Center),
            |ui| {
                ui.label(theme::text_body(label).color(palette.text_secondary));
            },
        );
        content(ui);
    });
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
    packer_labeled_row(ui, palette, label, |ui| {
        let input_w = (ui.available_width() - 96.0).max(200.0);
        text_input_with_menu(ui, palette, buf, input_w, hint, false);
        if ui
            .add(theme::animated_button(button_label, palette).min_size(Vec2::new(84.0, 26.0)))
            .clicked()
        {
            clicked = true;
        }
    });
    clicked
}
