use std::sync::Arc;

use egui::{
    Align2, Color32, CornerRadius, Margin, Painter, Pos2, ProgressBar, Rect, ScrollArea, Stroke,
    Ui, Vec2, Window,
};
use nyxia_hle::{
    GameSaveExportError, GameSaveInventory, ImportConflictPolicy, XGAMESAVE_DEFAULT_QUOTA_BYTES,
    browse_gamesave_root, clear_gamesave_root, delete_gamesave_container, export_loose_saves,
    import_loose_saves,
};
use nyxia_vfs::{TitleVfs, VfsNodeKind};

use super::widgets::primary_button;
use super::{NyxiaApp, SaveManagerConfirmAction};
use crate::artwork;
use crate::config::DEFAULT_SAVE_SLOT_ID;
use crate::library::{self, LibraryEntry, format_count, format_iec_bytes};
use crate::save_slots::{
    SaveRootSource, SaveSlotPaths, format_unix_timestamp_utc, resolve_slot_paths,
};
use crate::theme::{self, ThemePalette};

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
                            ui.allocate_exact_size(Vec2::new(72.0, 108.0), egui::Sense::hover());
                        if let Some(tex) = cover_tex {
                            artwork::paint_cover_texture(ui, cover_rect, tex, palette);
                        } else {
                            artwork::paint_procedural_cover(ui, cover_rect, &entry, palette);
                        }
                        ui.add_space(10.0);
                        ui.vertical(|ui| {
                            ui.label(
                                theme::text_mono_caption(entry.path.display().to_string())
                                    .color(palette.text_muted),
                            );
                            ui.add_space(6.0);
                            egui::Grid::new("inspect_grid")
                                .num_columns(2)
                                .spacing([18.0, 5.0])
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

                    modal_hairline(ui, palette);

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
                        inset_mono_pill(ui, palette, &crumb, palette.accent_bright);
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

                    ui.add_space(6.0);
                    egui::Frame::NONE
                        .fill(palette.bg_inset)
                        .stroke(Stroke::new(1.0, palette.border_hairline))
                        .corner_radius(CornerRadius::same(8))
                        .inner_margin(Margin::same(6))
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
                                    .max_height(184.0)
                                    .auto_shrink([false, false])
                                    .show(ui, |ui| {
                                        ui.spacing_mut().item_spacing.y = 2.0;
                                        for item in &self.inspect_vfs_entries {
                                            if item.kind == VfsNodeKind::Directory {
                                                if paint_vfs_row(
                                                    ui,
                                                    palette,
                                                    &item.name,
                                                    "DIR",
                                                    true,
                                                    self.deterministic,
                                                )
                                                .clicked()
                                                {
                                                    nav_target = Some(item.path.clone());
                                                }
                                            } else {
                                                let size_str = format_iec_bytes(item.size);
                                                let _ = paint_vfs_row(
                                                    ui,
                                                    palette,
                                                    &item.name,
                                                    &size_str,
                                                    false,
                                                    self.deterministic,
                                                );
                                            }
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

        self.render_save_manager_modal(ctx, palette);
        self.show_launch_viewport(ctx, palette);
    }

    pub(super) fn open_save_manager_modal(&mut self) {
        self.save_manager.open = true;
        self.save_manager.selected_slot_id = self.config.game_saves.active_slot_id.clone();
        self.save_manager.pending_action = None;
        self.save_manager.feedback = None;
        self.save_manager.expanded_containers.clear();
        self.refresh_save_manager_inventory();
    }

    pub(super) fn refresh_save_manager_inventory(&mut self) {
        if self.deterministic {
            self.save_manager.inventory = Some(Ok(GameSaveInventory {
                partitions: Vec::new(),
                used_bytes: 0,
                partition_quota_bytes: XGAMESAVE_DEFAULT_QUOTA_BYTES,
                skipped_files: 0,
            }));
            return;
        }
        if !self
            .config
            .game_saves
            .slots
            .iter()
            .any(|s| s.id == self.save_manager.selected_slot_id)
        {
            self.save_manager.selected_slot_id = self.config.game_saves.active_slot_id.clone();
        }
        let Some(root) = self.save_overview.location.root() else {
            self.save_manager.inventory = None;
            return;
        };
        match resolve_slot_paths(root, &self.save_manager.selected_slot_id) {
            Ok(paths) => {
                self.save_manager.inventory =
                    Some(browse_gamesave_root(&paths.gamesave_dir).map_err(|err| err.to_string()));
            }
            Err(err) => {
                self.save_manager.inventory = Some(Err(err.to_string()));
            }
        }
    }

    fn selected_save_manager_slot_paths(&self) -> Option<SaveSlotPaths> {
        let root = self.save_overview.location.root()?;
        resolve_slot_paths(root, &self.save_manager.selected_slot_id).ok()
    }

    fn render_save_manager_modal(&mut self, ctx: &egui::Context, palette: &ThemePalette) {
        if !self.save_manager.open {
            return;
        }
        if !self
            .config
            .game_saves
            .slots
            .iter()
            .any(|s| s.id == self.save_manager.selected_slot_id)
        {
            self.save_manager.selected_slot_id = self.config.game_saves.active_slot_id.clone();
        }

        let session_active = self.has_active_title_session();
        let loc = self.save_overview.location.clone();
        let source = loc.source();
        let is_persistent = loc.is_persistent();
        let slot_paths = self.selected_save_manager_slot_paths();
        let slots_snapshot = self.config.game_saves.slots.clone();
        let selected_slot_id = self.save_manager.selected_slot_id.clone();
        let selected_slot_label = slots_snapshot
            .iter()
            .find(|s| s.id == selected_slot_id)
            .map_or_else(|| selected_slot_id.clone(), |s| s.label.clone());
        let has_containers = matches!(
            self.save_manager.inventory.as_ref(),
            Some(Ok(inv)) if inv.total_containers() > 0
        );

        let (badge_bg, badge_fg, badge_border) = match source {
            SaveRootSource::CliFlag | SaveRootSource::EnvVar => (
                palette.badge_info_bg,
                palette.badge_info_fg,
                palette.badge_info_border,
            ),
            SaveRootSource::ConfigCustom | SaveRootSource::PlatformDefault => {
                (palette.accent_soft_bg, palette.accent_soft, palette.border)
            }
            SaveRootSource::DisabledByConfig | SaveRootSource::DisabledByEnv => (
                palette.badge_warn_bg,
                palette.badge_warn_fg,
                palette.badge_warn_border,
            ),
        };

        let mut close_modal = false;
        let mut switch_slot_id: Option<String> = None;
        let mut do_refresh = false;
        let mut do_open_folder = false;
        let mut do_export = false;
        let mut do_import = false;
        let mut do_confirm_action = false;
        let mut cancel_confirm_action = false;
        let mut toggle_expand_key: Option<(String, u64, String)> = None;
        let mut queue_delete_container: Option<SaveManagerConfirmAction> = None;
        let mut queue_clear_slot = false;

        Window::new("Save Manager")
            .collapsible(false)
            .resizable(false)
            .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
            .fixed_size(Vec2::new(720.0, 0.0))
            .show(ctx, |ui| {
                // Header: provenance + root display
                ui.horizontal_wrapped(|ui| {
                    theme::pill_badge(
                        ui,
                        source.badge_label(),
                        badge_bg,
                        badge_fg,
                        badge_border,
                    );
                    ui.label(
                        theme::text_mono_value(&self.save_overview.display_root)
                            .color(palette.text_secondary),
                    );
                    let slot_rel = if selected_slot_id == DEFAULT_SAVE_SLOT_ID {
                        "gamesave/".to_string()
                    } else {
                        format!("slots/{selected_slot_id}/gamesave/")
                    };
                    if is_persistent {
                        ui.label(theme::text_caption("·").color(palette.text_muted));
                        inset_mono_pill(ui, palette, &slot_rel, palette.accent_bright);
                    }
                });

                ui.add_space(8.0);

                // Slot selector inside recessed segmented control
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        theme::text_caption("Inspect slot:").color(palette.text_secondary),
                    );
                    theme::segmented_frame(palette).show(ui, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            ui.spacing_mut().item_spacing.x = 2.0;
                            for slot in &slots_snapshot {
                                let is_selected = slot.id == selected_slot_id;
                                let is_active = slot.id == self.config.game_saves.active_slot_id;
                                let pill_text = if is_active {
                                    format!("{} (active)", slot.label)
                                } else {
                                    slot.label.clone()
                                };
                                if ui
                                    .add(
                                        theme::animated_segment_button(
                                            &pill_text,
                                            is_selected,
                                            palette,
                                        )
                                        .small(),
                                    )
                                    .clicked()
                                    && !is_selected
                                {
                                    switch_slot_id = Some(slot.id.clone());
                                }
                            }
                        });
                    });
                });

                if session_active {
                    ui.add_space(6.0);
                    egui::Frame::NONE
                        .fill(palette.badge_warn_bg)
                        .stroke(Stroke::new(1.0, palette.badge_warn_border))
                        .corner_radius(CornerRadius::same(7))
                        .inner_margin(Margin::symmetric(10, 6))
                        .show(ui, |ui| {
                            ui.set_min_width(ui.available_width());
                            ui.label(
                                theme::text_caption(
                                    "A title session is currently running or shutting down. Exporting, importing, deleting containers, and clearing slots are disabled until the session finishes shutting down.",
                                )
                                .color(palette.badge_warn_fg),
                            );
                        });
                }

                ui.add_space(6.0);

                // Action toolbar
                ui.horizontal_wrapped(|ui| {
                    if ui
                        .add(theme::animated_small_button("Refresh", palette))
                        .clicked()
                    {
                        do_refresh = true;
                    }
                    if ui
                        .add_enabled(
                            is_persistent,
                            theme::animated_small_button("Open Folder", palette),
                        )
                        .clicked()
                    {
                        do_open_folder = true;
                    }
                    let export_btn = ui.add_enabled(
                        is_persistent && !session_active,
                        theme::animated_small_button("Export Loose Backup...", palette),
                    );
                    let export_btn = if session_active {
                        export_btn.on_disabled_hover_text(
                            "Wait for the active or shutting-down game session to finish before exporting saves.",
                        )
                    } else {
                        export_btn
                    };
                    if export_btn.clicked() {
                        do_export = true;
                    }
                    if ui
                        .add_enabled(
                            is_persistent && !session_active,
                            theme::animated_small_button("Import Loose Backup...", palette),
                        )
                        .clicked()
                    {
                        do_import = true;
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let clear_btn = ui.add_enabled(
                            is_persistent && !session_active && has_containers,
                            theme::animated_danger_button("Clear Slot...", palette).small(),
                        );
                        if clear_btn.clicked() {
                            queue_clear_slot = true;
                        }
                    });
                });

                // Inline confirmation banner for destructive / occupied-slot actions
                if let Some(pending) = self.save_manager.pending_action.clone() {
                    ui.add_space(6.0);
                    let (banner_bg, banner_border, prompt_text, confirm_label, cancel_label) =
                        match &pending {
                            SaveManagerConfirmAction::DeleteContainer {
                                slot_id,
                                container_name,
                                display_name,
                                ..
                            } => {
                                let label = if display_name.is_empty() {
                                    container_name.as_str()
                                } else {
                                    display_name.as_str()
                                };
                                (
                                    palette.badge_err_bg,
                                    palette.danger,
                                    format!(
                                        "Permanently delete container '{label}' ({container_name}) from slot '{slot_id}'?"
                                    ),
                                    "Confirm delete",
                                    "Cancel",
                                )
                            }
                            SaveManagerConfirmAction::ClearSlot {
                                slot_id,
                                slot_label,
                            } => (
                                palette.badge_err_bg,
                                palette.danger,
                                format!(
                                    "Permanently delete all XGameSave containers in slot '{slot_label}' [{slot_id}]?"
                                ),
                                "Confirm clear slot",
                                "Cancel",
                            ),
                            SaveManagerConfirmAction::ImportOccupiedSlot {
                                slot_id,
                                slot_label,
                                ..
                            } => (
                                palette.badge_warn_bg,
                                palette.badge_warn_border,
                                format!(
                                    "Slot '{slot_label}' [{slot_id}] already contains saved data. Back up existing saves to a timestamped sibling folder before importing, or refuse to keep current saves untouched?"
                                ),
                                "Back up existing & import",
                                "Refuse (keep existing)",
                            ),
                        };
                    egui::Frame::NONE
                        .fill(banner_bg)
                        .stroke(Stroke::new(1.0, banner_border))
                        .corner_radius(CornerRadius::same(7))
                        .inner_margin(Margin::symmetric(10, 7))
                        .show(ui, |ui| {
                            ui.set_min_width(ui.available_width());
                            ui.label(
                                theme::text_caption(prompt_text).color(palette.text_primary),
                            );
                            ui.add_space(4.0);
                            ui.horizontal(|ui| {
                                let confirm_btn = match &pending {
                                    SaveManagerConfirmAction::ImportOccupiedSlot { .. } => {
                                        primary_button(confirm_label, palette).small()
                                    }
                                    _ => theme::animated_danger_button(confirm_label, palette)
                                        .small(),
                                };
                                if ui.add_enabled(!session_active, confirm_btn).clicked() {
                                    do_confirm_action = true;
                                }
                                if ui
                                    .add(theme::animated_small_button(cancel_label, palette))
                                    .clicked()
                                {
                                    cancel_confirm_action = true;
                                }
                            });
                        });
                }

                // Feedback line
                if let Some(feedback) = &self.save_manager.feedback {
                    ui.add_space(4.0);
                    let (msg, color) = match feedback {
                        Ok(s) => (s.as_str(), palette.accent_bright),
                        Err(e) => (e.as_str(), palette.danger),
                    };
                    ui.label(theme::text_caption(msg).color(color));
                }

                modal_hairline(ui, palette);

                // Inventory view
                if !is_persistent {
                    theme::card_frame(palette)
                        .inner_margin(Margin::same(10))
                        .show(ui, |ui| {
                            ui.set_min_width(ui.available_width());
                            ui.label(
                                theme::text_caption(
                                    "Persistence is currently disabled (ephemeral mode). Enable persistent saves in Settings to browse, export, or import save slots.",
                                )
                                .color(palette.text_muted),
                            );
                        });
                } else {
                    match self.save_manager.inventory.as_ref() {
                        None => {
                            ui.label(
                                theme::text_caption("No save inventory loaded.")
                                    .color(palette.text_muted),
                            );
                        }
                        Some(Err(err)) => {
                            ui.label(
                                theme::text_caption(format!("Cannot browse save slot: {err}"))
                                    .color(palette.danger),
                            );
                        }
                        Some(Ok(inv)) => {
                            ui.horizontal_wrapped(|ui| {
                                ui.label(
                                    theme::text_caption(format!(
                                        "{} · {} · {} · {} used · {} per-partition quota",
                                        format_count(
                                            inv.partitions.len() as u64,
                                            "partition",
                                            "partitions"
                                        ),
                                        format_count(
                                            inv.total_containers() as u64,
                                            "container",
                                            "containers"
                                        ),
                                        format_count(inv.total_blobs() as u64, "blob", "blobs"),
                                        format_iec_bytes(inv.used_bytes),
                                        format_iec_bytes(inv.partition_quota_bytes),
                                    ))
                                    .color(palette.text_secondary),
                                );
                                if inv.skipped_files > 0 {
                                    theme::pill_badge(
                                        ui,
                                        &format!(
                                            "{} SKIPPED",
                                            format_count(
                                                inv.skipped_files as u64,
                                                "FILE",
                                                "FILES"
                                            )
                                        ),
                                        palette.badge_warn_bg,
                                        palette.badge_warn_fg,
                                        palette.badge_warn_border,
                                    );
                                }
                            });

                            ui.add_space(6.0);

                            if inv.is_empty() {
                                theme::card_frame(palette)
                                    .inner_margin(Margin::same(10))
                                    .show(ui, |ui| {
                                        ui.set_min_width(ui.available_width());
                                        ui.label(
                                            theme::text_caption(
                                                "No persisted XGameSave containers found in this slot yet.",
                                            )
                                            .color(palette.text_muted),
                                        );
                                    });
                            } else {
                                ScrollArea::vertical()
                                    .id_salt("save_manager_inventory_scroll")
                                    .max_height(300.0)
                                    .auto_shrink([false, false])
                                    .show(ui, |ui| {
                                        for part in &inv.partitions {
                                            theme::card_frame(palette)
                                                .inner_margin(Margin::symmetric(10, 8))
                                                .show(ui, |ui| {
                                                    ui.set_min_width(ui.available_width());
                                                    ui.horizontal_wrapped(|ui| {
                                                        ui.label(
                                                            theme::text_caption("SCID:")
                                                                .color(palette.text_muted),
                                                        );
                                                        ui.label(
                                                            theme::text_mono_value(&part.scid)
                                                                .color(palette.accent_bright),
                                                        );
                                                        ui.label(
                                                            theme::text_caption("· XUID:")
                                                                .color(palette.text_muted),
                                                        );
                                                        ui.label(
                                                            theme::text_mono_caption(format!(
                                                                "0x{:016X}",
                                                                part.xuid
                                                            ))
                                                            .color(palette.text_secondary),
                                                        );
                                                        if part.skipped_files > 0 {
                                                            theme::pill_badge(
                                                                ui,
                                                                &format!(
                                                                    "{} skipped",
                                                                    part.skipped_files
                                                                ),
                                                                palette.badge_warn_bg,
                                                                palette.badge_warn_fg,
                                                                palette.badge_warn_border,
                                                            );
                                                        }
                                                    });

                                                    ui.add_space(3.0);
                                                    let quota_frac = if part.quota_bytes == 0 {
                                                        0.0
                                                    } else {
                                                        (part.used_bytes as f32
                                                            / part.quota_bytes as f32)
                                                            .clamp(0.0, 1.0)
                                                    };
                                                    ui.horizontal_wrapped(|ui| {
                                                        ui.add(
                                                            ProgressBar::new(quota_frac)
                                                                .desired_width(140.0)
                                                                .desired_height(8.0)
                                                                .fill(palette.accent)
                                                                .animate(false),
                                                        );
                                                        ui.label(
                                                            theme::text_mono_caption(format!(
                                                                "{} / {} ({} remaining)",
                                                                format_iec_bytes(part.used_bytes),
                                                                format_iec_bytes(part.quota_bytes),
                                                                format_iec_bytes(
                                                                    part.remaining_quota_bytes
                                                                ),
                                                            ))
                                                            .color(palette.text_muted),
                                                        );
                                                    });

                                                    ui.add_space(4.0);
                                                    for container in &part.containers {
                                                        let expand_key = (
                                                            part.scid.clone(),
                                                            part.xuid,
                                                            container.name.clone(),
                                                        );
                                                        let is_expanded = self
                                                            .save_manager
                                                            .expanded_containers
                                                            .contains(&expand_key);
                                                        ui.horizontal_wrapped(|ui| {
                                                            let toggle_label = if is_expanded {
                                                                "v"
                                                            } else {
                                                                ">"
                                                            };
                                                            if ui
                                                                .add(
                                                                    theme::animated_small_button(
                                                                        toggle_label,
                                                                        palette,
                                                                    ),
                                                                )
                                                                .clicked()
                                                            {
                                                                toggle_expand_key =
                                                                    Some(expand_key.clone());
                                                            }
                                                            let title = if container
                                                                .display_name
                                                                .is_empty()
                                                            {
                                                                container.name.as_str()
                                                            } else {
                                                                container.display_name.as_str()
                                                            };
                                                            ui.label(
                                                                theme::text_body(title)
                                                                    .strong()
                                                                    .color(palette.text_primary),
                                                            );
                                                            if !container.display_name.is_empty()
                                                                && container.display_name
                                                                    != container.name
                                                            {
                                                                inset_mono_pill(
                                                                    ui,
                                                                    palette,
                                                                    &container.name,
                                                                    palette.text_muted,
                                                                );
                                                            }
                                                            ui.label(
                                                                theme::text_mono_caption(format!(
                                                                    "{} · {} · {}",
                                                                    format_count(
                                                                        container.blob_count()
                                                                            as u64,
                                                                        "blob",
                                                                        "blobs"
                                                                    ),
                                                                    format_iec_bytes(
                                                                        container.total_size_bytes
                                                                    ),
                                                                    format_unix_timestamp_utc(
                                                                        container
                                                                            .last_modified_unix_secs
                                                                    ),
                                                                ))
                                                                .color(palette.text_secondary),
                                                            );
                                                            ui.with_layout(
                                                                egui::Layout::right_to_left(
                                                                    egui::Align::Center,
                                                                ),
                                                                |ui| {
                                                                    if ui
                                                                        .add_enabled(
                                                                            !session_active,
                                                                            theme::animated_danger_button(
                                                                                "Delete",
                                                                                palette,
                                                                            )
                                                                            .small(),
                                                                        )
                                                                        .clicked()
                                                                    {
                                                                        queue_delete_container = Some(
                                                                            SaveManagerConfirmAction::DeleteContainer {
                                                                                slot_id: selected_slot_id.clone(),
                                                                                scid: part.scid.clone(),
                                                                                xuid: part.xuid,
                                                                                container_name: container.name.clone(),
                                                                                display_name: container.display_name.clone(),
                                                                            },
                                                                        );
                                                                    }
                                                                },
                                                            );
                                                        });

                                                        if is_expanded {
                                                            ui.indent(
                                                                (
                                                                    "save_blobs",
                                                                    &part.scid,
                                                                    part.xuid,
                                                                    &container.name,
                                                                ),
                                                                |ui| {
                                                                    if container.blobs.is_empty() {
                                                                        ui.label(
                                                                            theme::text_caption(
                                                                                "(No blobs in container)",
                                                                            )
                                                                            .color(palette.text_muted),
                                                                        );
                                                                    } else {
                                                                        for blob in &container.blobs {
                                                                            ui.horizontal(|ui| {
                                                                                ui.label(
                                                                                    theme::text_mono_caption(
                                                                                        &blob.name,
                                                                                    )
                                                                                    .color(
                                                                                        palette
                                                                                            .text_secondary,
                                                                                    ),
                                                                                );
                                                                                ui.with_layout(
                                                                                    egui::Layout::right_to_left(
                                                                                        egui::Align::Center,
                                                                                    ),
                                                                                    |ui| {
                                                                                        ui.label(
                                                                                            theme::text_mono_caption(
                                                                                                format_iec_bytes(
                                                                                                    blob.size_bytes,
                                                                                                ),
                                                                                            )
                                                                                            .color(
                                                                                                palette
                                                                                                    .text_muted,
                                                                                            ),
                                                                                        );
                                                                                    },
                                                                                );
                                                                            });
                                                                        }
                                                                    }
                                                                },
                                                            );
                                                        }
                                                    }
                                                });
                                            ui.add_space(6.0);
                                        }
                                    });
                            }
                        }
                    }
                }

                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    ui.label(
                        theme::text_caption(
                            "Loose folder backup/import uses manifest.json + payloads/. External third-party save adapters are planned for a follow-up update.",
                        )
                        .color(palette.text_muted),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.add(theme::animated_button("Close", palette)).clicked() {
                            close_modal = true;
                        }
                    });
                });
            });

        if let Some(key) = toggle_expand_key
            && !self.save_manager.expanded_containers.remove(&key)
        {
            self.save_manager.expanded_containers.insert(key);
        }
        if let Some(new_slot_id) = switch_slot_id {
            self.save_manager.selected_slot_id = new_slot_id;
            self.save_manager.pending_action = None;
            self.save_manager.feedback = None;
            self.save_manager.expanded_containers.clear();
            self.refresh_save_manager_inventory();
        }
        if do_refresh && !self.deterministic {
            self.refresh_save_overview();
            self.refresh_save_manager_inventory();
        }
        if do_open_folder && !self.deterministic {
            if let Some(paths) = &slot_paths {
                match super::open_local_folder(&paths.slot_dir) {
                    Ok(()) => {
                        self.save_manager.feedback =
                            Some(Ok(format!("Opened folder for slot '{}'.", paths.slot_id)));
                    }
                    Err(err) => {
                        self.save_manager.feedback = Some(Err(err));
                    }
                }
            }
        }
        if do_export && !self.deterministic && !session_active {
            if let Some(paths) = &slot_paths
                && let Some(dest_dir) = rfd::FileDialog::new()
                    .set_title("Choose an empty folder for loose save backup")
                    .pick_folder()
            {
                match export_loose_saves(&paths.gamesave_dir, &dest_dir) {
                    Ok(summary) => {
                        let skip_note = if summary.skipped_files > 0 {
                            format!(" ({} skipped)", summary.skipped_files)
                        } else {
                            String::new()
                        };
                        self.save_manager.feedback = Some(Ok(format!(
                            "Exported {}, {}, {} ({}){skip_note}.",
                            format_count(summary.partition_count as u64, "partition", "partitions"),
                            format_count(summary.container_count as u64, "container", "containers"),
                            format_count(summary.blob_count as u64, "blob", "blobs"),
                            format_iec_bytes(summary.total_bytes),
                        )));
                    }
                    Err(err) => {
                        self.save_manager.feedback = Some(Err(err.to_string()));
                    }
                }
            }
        }
        if do_import && !self.deterministic && !session_active {
            if let Some(paths) = &slot_paths
                && let Some(source_dir) = rfd::FileDialog::new()
                    .set_title("Select loose save backup folder (containing manifest.json)")
                    .pick_folder()
            {
                match import_loose_saves(
                    &source_dir,
                    &paths.gamesave_dir,
                    ImportConflictPolicy::FailIfNonEmpty,
                ) {
                    Ok(summary) => {
                        self.save_manager.pending_action = None;
                        self.save_manager.feedback = Some(Ok(format!(
                            "Imported {}, {}, {} ({}) into slot '{}'.",
                            format_count(summary.partition_count as u64, "partition", "partitions"),
                            format_count(summary.container_count as u64, "container", "containers"),
                            format_count(summary.blob_count as u64, "blob", "blobs"),
                            format_iec_bytes(summary.total_bytes),
                            paths.slot_id,
                        )));
                        self.refresh_save_overview();
                        self.refresh_save_manager_inventory();
                    }
                    Err(GameSaveExportError::TargetNonEmpty) => {
                        self.save_manager.pending_action =
                            Some(SaveManagerConfirmAction::ImportOccupiedSlot {
                                slot_id: selected_slot_id.clone(),
                                slot_label: selected_slot_label.clone(),
                                source_dir,
                            });
                        self.save_manager.feedback = None;
                    }
                    Err(err) => {
                        self.save_manager.feedback = Some(Err(err.to_string()));
                    }
                }
            }
        }
        if let Some(action) = queue_delete_container {
            self.save_manager.pending_action = Some(action);
            self.save_manager.feedback = None;
        }
        if queue_clear_slot {
            self.save_manager.pending_action = Some(SaveManagerConfirmAction::ClearSlot {
                slot_id: selected_slot_id,
                slot_label: selected_slot_label,
            });
            self.save_manager.feedback = None;
        }
        if cancel_confirm_action {
            self.save_manager.pending_action = None;
        } else if do_confirm_action && !self.deterministic && !session_active {
            if let Some(action) = self.save_manager.pending_action.take() {
                match action {
                    SaveManagerConfirmAction::DeleteContainer {
                        slot_id,
                        scid,
                        xuid,
                        container_name,
                        ..
                    } => {
                        if let Some(root) = self.save_overview.location.root() {
                            let del_res: Result<bool, String> = resolve_slot_paths(root, &slot_id)
                                .map_err(|e| e.to_string())
                                .and_then(|p| {
                                    delete_gamesave_container(
                                        &p.gamesave_dir,
                                        &scid,
                                        xuid,
                                        &container_name,
                                    )
                                    .map_err(|e| e.to_string())
                                });
                            match del_res {
                                Ok(true) => {
                                    self.save_manager.feedback = Some(Ok(format!(
                                        "Deleted container '{container_name}' from slot '{slot_id}'."
                                    )));
                                    self.refresh_save_overview();
                                    self.refresh_save_manager_inventory();
                                }
                                Ok(false) => {
                                    self.save_manager.feedback = Some(Ok(format!(
                                        "Container '{container_name}' was already absent."
                                    )));
                                    self.refresh_save_overview();
                                    self.refresh_save_manager_inventory();
                                }
                                Err(err) => {
                                    self.save_manager.feedback = Some(Err(err.to_string()));
                                }
                            }
                        }
                    }
                    SaveManagerConfirmAction::ClearSlot {
                        slot_id,
                        slot_label,
                    } => {
                        if let Some(root) = self.save_overview.location.root() {
                            match resolve_slot_paths(root, &slot_id) {
                                Ok(paths) => match clear_gamesave_root(&paths.gamesave_dir) {
                                    Ok(removed) => {
                                        self.save_manager.feedback = Some(Ok(format!(
                                            "Cleared {} from slot '{slot_label}' [{slot_id}].",
                                            format_count(removed as u64, "container", "containers")
                                        )));
                                        self.refresh_save_overview();
                                        self.refresh_save_manager_inventory();
                                    }
                                    Err(err) => {
                                        self.save_manager.feedback = Some(Err(err.to_string()));
                                    }
                                },
                                Err(err) => {
                                    self.save_manager.feedback = Some(Err(err.to_string()));
                                }
                            }
                        }
                    }
                    SaveManagerConfirmAction::ImportOccupiedSlot {
                        slot_id,
                        source_dir,
                        ..
                    } => {
                        if let Some(root) = self.save_overview.location.root() {
                            match resolve_slot_paths(root, &slot_id) {
                                Ok(paths) => match import_loose_saves(
                                    &source_dir,
                                    &paths.gamesave_dir,
                                    ImportConflictPolicy::BackupAndReplace,
                                ) {
                                    Ok(summary) => {
                                        let backup_note = summary
                                            .backup_dir_name
                                            .as_deref()
                                            .map(|name| {
                                                format!(" Previous saves backed up to '{name}'.")
                                            })
                                            .unwrap_or_default();
                                        self.save_manager.feedback = Some(Ok(format!(
                                            "Imported {}, {}, {} ({}) into slot '{slot_id}'.{backup_note}",
                                            format_count(
                                                summary.partition_count as u64,
                                                "partition",
                                                "partitions"
                                            ),
                                            format_count(
                                                summary.container_count as u64,
                                                "container",
                                                "containers"
                                            ),
                                            format_count(
                                                summary.blob_count as u64,
                                                "blob",
                                                "blobs"
                                            ),
                                            format_iec_bytes(summary.total_bytes),
                                        )));
                                        self.refresh_save_overview();
                                        self.refresh_save_manager_inventory();
                                    }
                                    Err(err) => {
                                        self.save_manager.feedback = Some(Err(err.to_string()));
                                    }
                                },
                                Err(err) => {
                                    self.save_manager.feedback = Some(Err(err.to_string()));
                                }
                            }
                        }
                    }
                }
            }
        }
        if close_modal {
            self.save_manager.open = false;
            self.save_manager.pending_action = None;
        }
    }
}

fn modal_hairline(ui: &mut Ui, palette: &ThemePalette) {
    ui.add_space(6.0);
    let (rect, _) =
        ui.allocate_exact_size(Vec2::new(ui.available_width(), 1.0), egui::Sense::hover());
    let y = rect.center().y;
    ui.painter().line_segment(
        [Pos2::new(rect.left(), y), Pos2::new(rect.right(), y)],
        Stroke::new(1.0, palette.border_hairline),
    );
    ui.add_space(6.0);
}

fn inset_mono_pill(ui: &mut Ui, palette: &ThemePalette, text: &str, fg: Color32) {
    egui::Frame::NONE
        .fill(palette.bg_inset)
        .stroke(Stroke::new(1.0, palette.border_hairline))
        .corner_radius(CornerRadius::same(5))
        .inner_margin(Margin::symmetric(6, 2))
        .show(ui, |ui| {
            ui.label(theme::text_mono_caption(text).color(fg));
        });
}

fn paint_vfs_row(
    ui: &mut Ui,
    palette: &ThemePalette,
    name: &str,
    right_meta: &str,
    is_dir: bool,
    deterministic: bool,
) -> egui::Response {
    let desired = Vec2::new(ui.available_width(), 24.0);
    let sense = if is_dir {
        egui::Sense::click()
    } else {
        egui::Sense::hover()
    };
    let (rect, mut resp) = ui.allocate_exact_size(desired, sense);

    if ui.is_rect_visible(rect) {
        let hovered = resp.hovered();
        let t = if deterministic {
            0.0
        } else {
            ui.ctx().animate_bool_with_time(resp.id, hovered, 0.12)
        };
        if t > 0.0 || hovered {
            let fill = Color32::TRANSPARENT
                .lerp_to_gamma(palette.bg_hover, if deterministic { 1.0 } else { t });
            ui.painter().rect_filled(rect, CornerRadius::same(5), fill);
        }

        let icon_rect = Rect::from_center_size(
            Pos2::new(rect.left() + 14.0, rect.center().y),
            Vec2::splat(12.0),
        );
        if is_dir {
            let icon_col = if palette.is_dark {
                palette.accent_bright
            } else {
                palette.accent
            };
            paint_vfs_folder_icon(ui.painter(), icon_rect, icon_col);
        } else {
            paint_vfs_file_icon(ui.painter(), icon_rect, palette.text_muted);
        }

        let meta_galley =
            egui::WidgetText::from(theme::text_mono_caption(right_meta).color(palette.text_muted))
                .into_galley(
                    ui,
                    Some(egui::TextWrapMode::Extend),
                    f32::INFINITY,
                    egui::TextStyle::Monospace,
                );
        let meta_x = rect.right() - 8.0 - meta_galley.size().x;
        let name_left = rect.left() + 26.0;
        let max_name_w = (meta_x - name_left - 10.0).max(40.0);

        let name_col = if is_dir {
            palette.text_primary
        } else {
            palette.text_secondary
        };
        let name_rt = if is_dir {
            theme::text_caption(name).strong().color(name_col)
        } else {
            theme::text_caption(name).color(name_col)
        };
        let name_galley = egui::WidgetText::from(name_rt).into_galley(
            ui,
            Some(egui::TextWrapMode::Truncate),
            max_name_w,
            egui::TextStyle::Body,
        );
        ui.painter().galley(
            Pos2::new(name_left, rect.center().y - name_galley.size().y * 0.5),
            name_galley,
            name_col,
        );
        ui.painter().galley(
            Pos2::new(meta_x, rect.center().y - meta_galley.size().y * 0.5),
            meta_galley,
            palette.text_muted,
        );
    }

    if is_dir && resp.hovered() {
        resp = resp.on_hover_cursor(egui::CursorIcon::PointingHand);
    }
    resp
}

fn paint_vfs_folder_icon(painter: &Painter, rect: Rect, color: Color32) {
    let stroke = Stroke::new(1.2, color);
    let l = rect.left() + 0.5;
    let r = rect.right() - 0.5;
    let t = rect.top() + 1.5;
    let b = rect.bottom() - 1.0;
    let tab_x = l + rect.width() * 0.40;
    let tab_y = t + 2.0;
    painter.add(egui::Shape::closed_line(
        vec![
            Pos2::new(l, t),
            Pos2::new(tab_x, t),
            Pos2::new(tab_x + 1.5, tab_y),
            Pos2::new(r, tab_y),
            Pos2::new(r, b),
            Pos2::new(l, b),
        ],
        stroke,
    ));
}

fn paint_vfs_file_icon(painter: &Painter, rect: Rect, color: Color32) {
    let stroke = Stroke::new(1.15, color);
    let l = rect.left() + 2.0;
    let r = rect.right() - 2.0;
    let t = rect.top() + 1.0;
    let b = rect.bottom() - 1.0;
    let fold = 3.0;
    painter.add(egui::Shape::closed_line(
        vec![
            Pos2::new(l, t),
            Pos2::new(r - fold, t),
            Pos2::new(r, t + fold),
            Pos2::new(r, b),
            Pos2::new(l, b),
        ],
        stroke,
    ));
}
