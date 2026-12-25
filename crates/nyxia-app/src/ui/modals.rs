use std::sync::Arc;

use egui::{Align2, Margin, ScrollArea, Vec2, Window};
use nyxia_vfs::{TitleVfs, VfsNodeKind};

use super::NyxiaApp;
use crate::artwork;
use crate::library::{self, LibraryEntry, format_count, format_iec_bytes};
use crate::theme::{self, AnimatedButton, ButtonVariant, ThemePalette};

impl NyxiaApp {
    pub(super) fn open_inspect_modal(&mut self, entry: LibraryEntry) {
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

    pub(super) fn render_modals(&mut self, ctx: &egui::Context, palette: &ThemePalette) {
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
                                theme::text_caption(entry.path.display().to_string())
                                    .color(palette.text_muted),
                            );
                            ui.add_space(6.0);
                            egui::Grid::new("inspect_grid")
                                .num_columns(2)
                                .spacing([16.0, 4.0])
                                .show(ui, |ui| {
                                    ui.label(
                                        theme::text_caption("Kind").color(palette.text_secondary),
                                    );
                                    ui.label(
                                        theme::text_mono_value(entry.kind.badge_label())
                                            .color(palette.text_primary),
                                    );
                                    ui.end_row();
                                    ui.label(
                                        theme::text_caption("Logical / on-disk")
                                            .color(palette.text_secondary),
                                    );
                                    ui.label(
                                        theme::text_mono_value(format!(
                                            "{} / {} ({:.1}% saved)",
                                            format_iec_bytes(entry.logical_bytes),
                                            format_iec_bytes(entry.container_bytes),
                                            entry.space_saved_pct()
                                        ))
                                        .color(palette.text_primary),
                                    );
                                    ui.end_row();
                                    ui.label(
                                        theme::text_caption("Files / folders")
                                            .color(palette.text_secondary),
                                    );
                                    ui.label(
                                        theme::text_mono_value(format!(
                                            "{} / {}",
                                            format_count(entry.file_count, "file", "files"),
                                            format_count(entry.dir_count, "folder", "folders")
                                        ))
                                        .color(palette.text_primary),
                                    );
                                    ui.end_row();
                                    ui.label(
                                        theme::text_caption("Chunks (Z/R/0/P)")
                                            .color(palette.text_secondary),
                                    );
                                    ui.label(
                                        theme::text_mono_value(format!(
                                            "{} ({} / {} / {} / {})",
                                            entry.chunk_count,
                                            entry.zstd_chunks,
                                            entry.raw_chunks,
                                            entry.zero_chunks,
                                            entry.parent_ref_chunks
                                        ))
                                        .color(palette.text_primary),
                                    );
                                    ui.end_row();
                                    ui.label(
                                        theme::text_caption("BLAKE3 root")
                                            .color(palette.text_secondary),
                                    );
                                    ui.label(
                                        theme::text_mono_caption(&entry.root_hash_hex)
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
                            theme::text_body("Virtual file browser")
                                .strong()
                                .color(palette.text_primary),
                        );
                        let crumb = if self.inspect_vfs_path.is_empty() {
                            "/".to_string()
                        } else {
                            format!("/{}", self.inspect_vfs_path)
                        };
                        ui.label(theme::text_mono_value(crumb).color(palette.accent_bright));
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
                                    theme::text_caption(format!("Cannot browse archive: {err}"))
                                        .color(palette.danger),
                                );
                            } else if self.inspect_vfs_entries.is_empty() {
                                ui.label(
                                    theme::text_caption("(Empty folder)").color(palette.text_muted),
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
                                                        theme::text_caption(&item.name)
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
                                                            theme::text_mono_caption(size_label)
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
                            .add(theme::animated_button("Set cover art...", palette))
                            .clicked()
                        {
                            modal_set_art = Some(entry.clone());
                        }
                        if ui
                            .add_enabled(
                                !self.jobs.is_art_fetching(),
                                theme::animated_button("Fetch cover art", palette),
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
}
