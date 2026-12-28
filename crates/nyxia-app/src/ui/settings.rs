use std::f32::consts::PI;
use std::path::PathBuf;

use egui::{
    Color32, CornerRadius, Margin, Painter, Pos2, ProgressBar, Rect, ScrollArea, Stroke, Ui, Vec2,
};

use super::widgets::{accent_button, primary_button, text_input_with_menu, theme_swatch_button};
use super::{NyxiaApp, SettingsSection};
use crate::artwork;
use crate::config::{
    ConfigStorageStatus, DEFAULT_SAVE_SLOT_ID, MouseReleaseShortcut, NyxiaConfig,
    UserProfileConfig, default_thread_count,
};
use crate::input_mapping::{
    BindableKey, ControlSlot, InputMapping, InputPreset, contextual_hotkey_note,
    reserved_hotkey_reason,
};
use crate::library::{self, format_count};
use crate::perf_hud::PerfOverlayLevel;
use crate::save_slots::{
    SaveRootSource, create_save_slot, delete_save_slot, delete_save_slot_data, duplicate_save_slot,
    rename_save_slot, resolve_active_slot_paths, select_active_save_slot,
};
use crate::theme::{self, AnimatedButton, ButtonVariant, ThemeId, ThemePalette};
use crate::upscale::{FrameCapMode, Fsr4Tier, UpscalerBackend, UpscalerQuality};

impl NyxiaApp {
    /// Render the `176px` inner left Settings category rail (Concept B 2-pane layout).
    pub(super) fn render_settings_rail(&mut self, ui: &mut Ui, palette: &ThemePalette) {
        let rail_bg = palette.bg_sidebar.lerp_to_gamma(palette.bg_canvas, 0.35);
        egui::Panel::left("nyxia_settings_rail")
            .resizable(false)
            .exact_size(176.0)
            .show_separator_line(false)
            .frame(egui::Frame::NONE.fill(rail_bg).inner_margin(Margin {
                left: 10,
                right: 10,
                top: 36,
                bottom: 18,
            }))
            .show(ui, |ui| {
                let panel_clip = ui.clip_rect();
                let right_x = panel_clip.right() - 0.5;
                ui.painter().line_segment(
                    [
                        Pos2::new(right_x, panel_clip.top()),
                        Pos2::new(right_x, panel_clip.bottom()),
                    ],
                    Stroke::new(1.0, palette.border_hairline),
                );

                if !self.deterministic {
                    let drag_band = Rect::from_min_size(
                        panel_clip.min,
                        Vec2::new(panel_clip.width(), super::chrome::CHROME_BAR_HEIGHT),
                    );
                    super::chrome::attach_window_drag_area(
                        ui,
                        drag_band,
                        ui.make_persistent_id("nyxia_settings_rail_drag"),
                    );
                }

                // Quiet micro-header aligned with category icons below.
                ui.horizontal(|ui| {
                    ui.add_space(9.0);
                    ui.label(
                        theme::text_badge("SETTINGS")
                            .strong()
                            .color(palette.text_muted),
                    );
                });
                ui.add_space(10.0);

                ui.spacing_mut().item_spacing.y = 3.0;
                for section in SettingsSection::ALL {
                    self.settings_rail_item(ui, palette, section);
                }
            });
    }

    fn settings_rail_item(
        &mut self,
        ui: &mut Ui,
        palette: &ThemePalette,
        section: SettingsSection,
    ) {
        let selected = self.settings_section == section;
        let desired = Vec2::new(ui.available_width(), 32.0);
        let (rect, mut resp) = ui.allocate_exact_size(desired, egui::Sense::click());

        if ui.is_rect_visible(rect) {
            let hovered = resp.hovered();
            let pressed = resp.is_pointer_button_down_on();
            let t = if self.deterministic {
                0.0
            } else {
                ui.ctx().animate_bool_with_time(resp.id, hovered, 0.14)
            };

            let fill = if selected {
                palette.accent_soft_bg
            } else if pressed {
                palette.bg_hover
            } else {
                Color32::TRANSPARENT.lerp_to_gamma(palette.bg_hover, t)
            };
            let stroke = if selected {
                Stroke::new(
                    1.0,
                    palette.accent.lerp_to_gamma(palette.border_subtle, 0.35),
                )
            } else {
                Stroke::NONE
            };

            let painter = ui.painter();
            painter.rect(
                rect,
                CornerRadius::same(7),
                fill,
                stroke,
                egui::StrokeKind::Inside,
            );

            // Crisp 3px inset left accent indicator bar on the active category.
            if selected {
                let bar = Rect::from_min_size(
                    Pos2::new(rect.left() + 3.0, rect.center().y - 8.0),
                    Vec2::new(3.0, 16.0),
                );
                painter.rect_filled(bar, CornerRadius::same(2), palette.accent);
            }

            let icon_rect = Rect::from_center_size(
                Pos2::new(rect.left() + 18.0, rect.center().y),
                Vec2::splat(12.5),
            );
            let icon_color = if selected {
                if palette.is_dark {
                    palette.accent_bright
                } else {
                    palette.accent
                }
            } else {
                palette.text_muted.lerp_to_gamma(palette.text_secondary, t)
            };
            paint_settings_section_icon(painter, icon_rect, section, icon_color);

            let text_col = if selected {
                palette.text_primary
            } else {
                palette
                    .text_secondary
                    .lerp_to_gamma(palette.text_primary, t)
            };
            let label_rt = if selected {
                theme::text_body(section.label()).strong().color(text_col)
            } else {
                theme::text_body(section.label()).color(text_col)
            };
            let galley = egui::WidgetText::from(label_rt).into_galley(
                ui,
                Some(egui::TextWrapMode::Truncate),
                (rect.width() - 38.0).max(40.0),
                egui::TextStyle::Body,
            );
            let text_pos = Pos2::new(rect.left() + 31.0, rect.center().y - galley.size().y * 0.5);
            painter.galley(text_pos, galley, text_col);
        }

        if resp.hovered() {
            resp = resp.on_hover_cursor(egui::CursorIcon::PointingHand);
        }
        if resp.clicked() {
            if self.settings_section != section {
                if section != SettingsSection::Controls {
                    self.capturing_control = None;
                }
                self.settings_section = section;
            }
        }
    }

    pub(super) fn render_settings_tab(&mut self, ui: &mut Ui, palette: &ThemePalette) {
        if self.settings_section != SettingsSection::Controls {
            self.capturing_control = None;
        }

        let section = self.settings_section;
        ui.vertical(|ui| {
            ui.spacing_mut().item_spacing.y = 3.0;
            ui.label(theme::text_page_title(section.title()).color(palette.text_primary));
            ui.label(theme::text_caption(section.subtitle()).color(palette.text_muted));
        });

        ui.add_space(12.0);

        ScrollArea::vertical()
            .id_salt(("nyxia_settings_detail", section as usize))
            .auto_shrink([false, false])
            .show(ui, |ui| match section {
                SettingsSection::Appearance => self.render_appearance_section(ui, palette),
                SettingsSection::Library => self.render_library_section(ui, palette),
                SettingsSection::Saves => self.render_saves_section(ui, palette),
                SettingsSection::Graphics => self.render_graphics_section(ui, palette),
                SettingsSection::Upscaling => self.render_upscaling_section(ui, palette),
                SettingsSection::ShaderCache => self.render_shader_cache_section(ui, palette),
                SettingsSection::WindowAudio => self.render_window_audio_section(ui, palette),
                SettingsSection::Controls => self.render_controls_section(ui, palette),
                SettingsSection::ProfileUpdates => {
                    self.render_profile_updates_section(ui, palette);
                }
            });
    }

    fn reset_all_settings_to_defaults(&mut self, ctx: &egui::Context) {
        self.config = NyxiaConfig::default();
        self.capturing_control = None;
        self.controls_feedback = None;
        self.save_custom_root_input.clear();
        self.save_new_slot_label.clear();
        self.save_rename_slot_id = None;
        self.save_rename_label_input.clear();
        self.save_pending_delete_slot_id = None;
        self.save_settings_feedback = None;
        self.packer_chunk_kib = self.config.default_chunk_kib;
        self.packer_zstd_level = self.config.default_zstd_level;
        self.packer_threads = default_thread_count();
        self.packer_align_4k = self.config.align_4k;
        self.applied_theme = None;
        self.ensure_theme_applied(ctx);
        if !self.deterministic {
            self.persist_config();
            self.refresh_save_overview();
            self.rescan_library();
        }
    }

    // -------------------------------------------------------------------------
    // Section 1: Appearance
    // -------------------------------------------------------------------------
    fn render_appearance_section(&mut self, ui: &mut Ui, palette: &ThemePalette) {
        let active_note = format!("Active: {}", self.config.theme.label());
        section_heading(ui, palette, "Theme", Some(&active_note));

        let mut chosen_theme = None;
        ui.scope(|ui| {
            ui.spacing_mut().item_spacing.x = 8.0;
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
            ui.add_space(8.0);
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
        });
        if let Some(new_theme) = chosen_theme {
            self.set_theme(ui.ctx(), new_theme);
        }

        ui.add_space(14.0);

        section_heading(ui, palette, "Cover Artwork", None);
        grouped_card(ui, palette, |ui| {
            // Row 1: Online cover art fetch toggle
            setting_row(
                ui,
                palette,
                "Fetch cover art online",
                "Resolve 2:3 vertical posters for scanned titles when local artwork is absent",
                56.0,
                |ui| {
                    if theme::toggle_switch(ui, &mut self.config.allow_online_art, palette)
                        .changed()
                        && !self.deterministic
                    {
                        self.persist_config();
                    }
                },
            );

            row_hairline(ui, palette);

            // Row 2: SteamGridDB API key
            let mut key_lost_focus = false;
            let show_key = self.show_sgdb_key;
            let mut toggle_show = false;
            setting_row(
                ui,
                palette,
                "SteamGridDB API key",
                "Optional personal token stored locally for unthrottled metadata queries",
                262.0,
                |ui| {
                    if ui
                        .add(theme::animated_button(
                            if show_key { "Hide" } else { "Show" },
                            palette,
                        ))
                        .clicked()
                    {
                        toggle_show = true;
                    }
                    let resp = text_input_with_menu(
                        ui,
                        palette,
                        &mut self.config.steamgriddb_api_key,
                        180.0,
                        "Optional (Steam fallback)",
                        !show_key,
                    );
                    if resp.lost_focus() {
                        key_lost_focus = true;
                    }
                },
            );
            if toggle_show {
                self.show_sgdb_key = !self.show_sgdb_key;
            }
            if key_lost_focus && !self.deterministic {
                self.persist_config();
            }

            row_hairline(ui, palette);

            // Row 3: Local poster cache
            let cache_subtitle = if let Some(msg) = &self.art_feedback {
                msg.clone()
            } else {
                format!("Cached artwork stored in {}", self.art_cache_dir.display())
            };
            let mut clear_clicked = false;
            setting_row(
                ui,
                palette,
                "Local poster cache",
                &cache_subtitle,
                120.0,
                |ui| {
                    if ui
                        .add(theme::animated_button("Clear Cache", palette))
                        .clicked()
                    {
                        clear_clicked = true;
                    }
                },
            );
            if clear_clicked && !self.deterministic {
                match artwork::clear_art_cache(&self.art_cache_dir) {
                    Ok(n) => {
                        self.art_textures.clear();
                        self.art_feedback = Some(format!(
                            "Cleared {}.",
                            format_count(n as u64, "cached cover", "cached covers")
                        ));
                    }
                    Err(err) => {
                        self.art_feedback = Some(format!("Failed to clear cover art cache: {err}"));
                    }
                }
            }
        });

        ui.add_space(14.0);

        section_heading(ui, palette, "Storage & Config", None);
        theme::card_frame(palette)
            .inner_margin(Margin::symmetric(16, 10))
            .show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                let is_fallback = matches!(
                    self.config_status,
                    ConfigStorageStatus::InMemoryFallback { .. }
                );
                let dot_color = if is_fallback {
                    palette.badge_warn_fg
                } else {
                    palette.accent
                };
                let config_path = self.config_status.path().to_path_buf();
                let config_name = config_path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("nyxia-config.json")
                    .to_string();
                let storage_mode = if is_fallback { "In-memory" } else { "Portable" };
                let (state_text, state_color) = if is_fallback {
                    ("Defaults active", palette.badge_warn_fg)
                } else {
                    ("Auto-saved", palette.accent_bright)
                };
                let path_tooltip = format!(
                    "{} (schema v{})",
                    config_path.display(),
                    self.config.version
                );

                let mut reset_clicked = false;
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;
                    let (dot_rect, _) =
                        ui.allocate_exact_size(Vec2::splat(7.0), egui::Sense::hover());
                    ui.painter()
                        .circle_filled(dot_rect.center(), 3.2, dot_color);

                    egui::Frame::NONE
                        .fill(palette.bg_inset)
                        .stroke(Stroke::new(1.0, palette.border_hairline))
                        .corner_radius(CornerRadius::same(5))
                        .inner_margin(Margin::symmetric(8, 3))
                        .show(ui, |ui| {
                            ui.label(
                                theme::text_mono_value(&config_name)
                                    .strong()
                                    .color(palette.text_primary),
                            )
                            .on_hover_text(&path_tooltip);
                        });

                    ui.label(theme::text_caption("·").color(palette.text_muted));
                    ui.label(theme::text_caption(storage_mode).color(palette.text_secondary));
                    ui.label(theme::text_caption("·").color(palette.text_muted));
                    ui.label(theme::text_caption(state_text).strong().color(state_color));

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .add(theme::animated_button("Reset Defaults", palette))
                            .clicked()
                        {
                            reset_clicked = true;
                        }
                    });
                });

                if let Some(Err(err)) = &self.config_feedback {
                    ui.add_space(6.0);
                    ui.label(theme::text_caption(err).color(palette.badge_warn_fg));
                }

                if reset_clicked {
                    self.reset_all_settings_to_defaults(ui.ctx());
                }
            });
    }

    // -------------------------------------------------------------------------
    // Section 2: Library & Paths
    // -------------------------------------------------------------------------
    fn render_library_section(&mut self, ui: &mut Ui, palette: &ThemePalette) {
        let count_note = format!(
            "{} · {}",
            format_count(self.config.library_dirs.len() as u64, "folder", "folders"),
            format_count(
                self.config.library_files.len() as u64,
                "archive",
                "archives"
            )
        );
        section_heading(
            ui,
            palette,
            "Library folders & standalone .szvd archives",
            Some(&count_note),
        );

        grouped_card(ui, palette, |ui| {
            let mut remove_dir_idx: Option<usize> = None;
            let mut remove_file_idx: Option<usize> = None;
            let total_items = self.config.library_dirs.len() + self.config.library_files.len();

            if total_items == 0 {
                ui.label(
                    theme::text_caption(
                        "No library folders or standalone .szvd archives configured yet.",
                    )
                    .color(palette.text_muted),
                );
            } else {
                let mut rendered = 0usize;
                for (i, dir) in self.config.library_dirs.iter().enumerate() {
                    if rendered > 0 {
                        row_hairline(ui, palette);
                    }
                    rendered += 1;
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 8.0;
                        let (icon_rect, _) =
                            ui.allocate_exact_size(Vec2::splat(14.0), egui::Sense::hover());
                        let icon_col = if palette.is_dark {
                            palette.accent_bright
                        } else {
                            palette.accent
                        };
                        paint_folder_icon(ui.painter(), icon_rect, icon_col);
                        inset_tag(ui, palette, "FOLDER");
                        ui.label(
                            theme::text_mono_value(dir.display().to_string())
                                .color(palette.text_primary),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.add(subtle_remove_button("Remove", palette)).clicked() {
                                remove_dir_idx = Some(i);
                            }
                        });
                    });
                }

                for (i, file) in self.config.library_files.iter().enumerate() {
                    if rendered > 0 {
                        row_hairline(ui, palette);
                    }
                    rendered += 1;
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 8.0;
                        let (icon_rect, _) =
                            ui.allocate_exact_size(Vec2::splat(14.0), egui::Sense::hover());
                        let icon_col = if palette.is_dark {
                            palette.accent_bright
                        } else {
                            palette.accent
                        };
                        paint_archive_icon(ui.painter(), icon_rect, icon_col);
                        inset_tag(ui, palette, "SZVD");
                        ui.label(
                            theme::text_mono_value(file.display().to_string())
                                .color(palette.text_primary),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.add(subtle_remove_button("Remove", palette)).clicked() {
                                remove_file_idx = Some(i);
                            }
                        });
                    });
                }
            }

            if let Some(idx) = remove_dir_idx {
                self.config.library_dirs.remove(idx);
                if !self.deterministic {
                    self.persist_config();
                    self.rescan_library();
                }
            }
            if let Some(idx) = remove_file_idx {
                self.config.library_files.remove(idx);
                if !self.deterministic {
                    self.persist_config();
                    self.rescan_library();
                }
            }

            row_hairline(ui, palette);

            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing.x = 8.0;
                text_input_with_menu(
                    ui,
                    palette,
                    &mut self.new_dir_input,
                    236.0,
                    "Enter library folder or .szvd path...",
                    false,
                );
                if ui
                    .add(theme::animated_button("+ Add path", palette))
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
                        if changed && !self.deterministic {
                            self.persist_config();
                            self.rescan_library();
                        }
                        self.new_dir_input.clear();
                    }
                }
                if ui
                    .add(theme::animated_button("Browse folder...", palette))
                    .clicked()
                    && !self.deterministic
                {
                    self.pick_and_add_library_folder();
                }
                if ui
                    .add(theme::animated_button("Add .szvd...", palette))
                    .clicked()
                    && !self.deterministic
                {
                    self.pick_and_add_szvd_file();
                }
                if ui.add(accent_button("Rescan", palette)).clicked() && !self.deterministic {
                    self.rescan_library();
                }
            });
        });

        ui.add_space(18.0);

        section_heading(ui, palette, "Portable Configuration", None);
        grouped_card(ui, palette, |ui| {
            let is_fallback = matches!(
                self.config_status,
                ConfigStorageStatus::InMemoryFallback { .. }
            );
            let mut reset_clicked = false;
            ui.horizontal_wrapped(|ui| {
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
                ui.label(
                    theme::text_mono_value(format!(
                        "{} (schema v{})",
                        self.config_status.path().display(),
                        self.config.version
                    ))
                    .color(palette.text_secondary),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui
                        .add(theme::animated_button("Reset Defaults", palette))
                        .clicked()
                    {
                        reset_clicked = true;
                    }
                });
            });
            if let Some(feedback) = &self.config_feedback {
                ui.add_space(6.0);
                let (msg, color) = match feedback {
                    Ok(s) => (s.as_str(), palette.accent_bright),
                    Err(e) => (e.as_str(), palette.badge_warn_fg),
                };
                ui.label(theme::text_caption(msg).color(color));
            }
            if reset_clicked {
                self.reset_all_settings_to_defaults(ui.ctx());
            }
        });
    }

    // -------------------------------------------------------------------------
    // Section 3: Game Saves (#942 preserved 100%)
    // -------------------------------------------------------------------------
    fn render_saves_section(&mut self, ui: &mut Ui, palette: &ThemePalette) {
        let session_active = self.has_active_title_session();
        let loc = self.save_overview.location.clone();
        let source = loc.source();
        let is_external_override = loc.is_overridden_by_cli_or_env();
        let is_persistent = loc.is_persistent();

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

        let mut persist = false;
        let mut refresh_overview = false;

        // Top action bar: provenance badge, lock indicator, Open Folder & Open Save Manager
        ui.horizontal(|ui| {
            ui.label(
                theme::text_body("Storage & Persistence")
                    .strong()
                    .color(palette.text_primary),
            );
            theme::pill_badge(ui, source.badge_label(), badge_bg, badge_fg, badge_border);
            if session_active {
                let lock_label = self.locked_save_slot_id().map_or_else(
                    || "LOCKED IN SESSION".to_string(),
                    |id| format!("LOCKED · {id}"),
                );
                theme::pill_badge(
                    ui,
                    &lock_label,
                    palette.badge_warn_bg,
                    palette.badge_warn_fg,
                    palette.badge_warn_border,
                );
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui
                    .add(primary_button("Open Save Manager", palette))
                    .clicked()
                {
                    self.open_save_manager_modal();
                }
                let open_btn = ui.add_enabled(
                    is_persistent,
                    theme::animated_button("Open Folder", palette),
                );
                let open_btn = if !is_persistent {
                    open_btn.on_disabled_hover_text(
                        "Save persistence is currently ephemeral (no host folder).",
                    )
                } else {
                    open_btn
                };
                if open_btn.clicked() && !self.deterministic {
                    match resolve_active_slot_paths(&loc, &self.config.game_saves) {
                        Ok(Some(paths)) => match super::open_local_folder(&paths.slot_dir) {
                            Ok(()) => {
                                self.save_settings_feedback = Some(Ok(format!(
                                    "Opened save folder for slot '{}'.",
                                    paths.slot_id
                                )));
                            }
                            Err(err) => {
                                self.save_settings_feedback = Some(Err(err));
                            }
                        },
                        Ok(None) => {
                            self.save_settings_feedback = Some(Err(
                                "Save storage is ephemeral (no folder to open).".to_string(),
                            ));
                        }
                        Err(err) => {
                            self.save_settings_feedback = Some(Err(err.to_string()));
                        }
                    }
                }
            });
        });
        ui.add_space(6.0);

        grouped_card(ui, palette, |ui| {
            // Row 1: Persistent saves toggle switch
            let mut enabled = self.config.game_saves.enabled;
            let mut toggle_changed = false;
            setting_row(
                ui,
                palette,
                "Persistent game saves",
                "Persist XGameSave containers and console drives to disk across title sessions",
                56.0,
                |ui| {
                    ui.add_enabled_ui(!is_external_override && !session_active, |ui| {
                        let resp = theme::toggle_switch(ui, &mut enabled, palette);
                        let resp = if is_external_override {
                            resp.on_disabled_hover_text(
                                "Persistence is controlled by --save-dir or NYXIA_SAVE_DIR for this session.",
                            )
                        } else if session_active {
                            resp.on_disabled_hover_text(
                                "Stop active game sessions before changing save persistence.",
                            )
                        } else {
                            resp
                        };
                        if resp.changed() {
                            toggle_changed = true;
                        }
                    });
                },
            );
            if toggle_changed && !self.deterministic {
                self.config.game_saves.enabled = enabled;
                self.save_settings_feedback = Some(Ok(if enabled {
                    "Persistent game saves enabled.".to_string()
                } else {
                    "Game saves set to ephemeral (in-memory only).".to_string()
                }));
                persist = true;
                refresh_overview = true;
            }

            row_hairline(ui, palette);

            // Row 2: Effective save root & storage usage readout
            let usage_readout = format!(
                "{} · {} · {} · {} used",
                format_count(self.config.game_saves.slots.len() as u64, "slot", "slots"),
                format_count(
                    self.save_overview.total_containers as u64,
                    "container",
                    "containers"
                ),
                format_count(self.save_overview.total_blobs as u64, "blob", "blobs"),
                library::format_iec_bytes(self.save_overview.total_used_bytes),
            );
            ui.horizontal(|ui| {
                ui.vertical(|ui| {
                    ui.spacing_mut().item_spacing.y = 2.0;
                    ui.horizontal_wrapped(|ui| {
                        ui.label(
                            theme::text_body("Effective save root")
                                .strong()
                                .color(palette.text_primary),
                        );
                        ui.label(
                            theme::text_caption(format!("({})", source.display_label()))
                                .color(palette.text_muted),
                        );
                    });
                    ui.label(
                        theme::text_mono_caption(&self.save_overview.display_root)
                            .color(palette.text_secondary),
                    );
                });
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    egui::Frame::NONE
                        .fill(palette.bg_inset)
                        .stroke(Stroke::new(1.0, palette.border_hairline))
                        .corner_radius(CornerRadius::same(6))
                        .inner_margin(Margin::symmetric(9, 4))
                        .show(ui, |ui| {
                            ui.label(
                                theme::text_mono_caption(&usage_readout)
                                    .color(palette.text_secondary),
                            );
                        });
                });
            });

            if is_external_override {
                ui.add_space(8.0);
                let override_note = match source {
                    SaveRootSource::CliFlag => {
                        "Overridden by --save-dir CLI flag: custom folder and persistence settings are disabled so the launcher always uses the active CLI root."
                    }
                    SaveRootSource::EnvVar => {
                        "Overridden by NYXIA_SAVE_DIR: custom folder and persistence settings are disabled while this environment variable is set."
                    }
                    SaveRootSource::DisabledByEnv => {
                        "NYXIA_SAVE_DIR disables persistence for this session (ephemeral mode). Unset NYXIA_SAVE_DIR to edit save storage settings."
                    }
                    _ => "",
                };
                egui::Frame::NONE
                    .fill(badge_bg)
                    .stroke(Stroke::new(1.0, badge_border))
                    .corner_radius(CornerRadius::same(7))
                    .inner_margin(Margin::symmetric(10, 6))
                    .show(ui, |ui| {
                        ui.set_min_width(ui.available_width());
                        ui.label(theme::text_caption(override_note).color(badge_fg));
                    });
            }

            row_hairline(ui, palette);

            // Row 3: Custom save root editor
            let can_edit_root = !is_external_override && !session_active;
            ui.add_enabled_ui(can_edit_root, |ui| {
                ui.label(
                    theme::text_body("Custom save folder")
                        .strong()
                        .color(palette.text_primary),
                );
                ui.add_space(4.0);
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing.x = 8.0;
                    text_input_with_menu(
                        ui,
                        palette,
                        &mut self.save_custom_root_input,
                        280.0,
                        "Platform default save folder",
                        false,
                    );
                    if ui.add(theme::animated_button("Apply", palette)).clicked()
                        && !self.deterministic
                    {
                        let trimmed = self.save_custom_root_input.trim();
                        if trimmed.is_empty() {
                            self.config.game_saves.custom_root = None;
                            self.save_custom_root_input.clear();
                            self.save_settings_feedback = Some(Ok(
                                "Reset custom save folder to platform default.".to_string(),
                            ));
                            persist = true;
                            refresh_overview = true;
                        } else {
                            let candidate = PathBuf::from(trimmed);
                            if matches!(std::fs::metadata(&candidate), Ok(m) if !m.is_dir()) {
                                self.save_settings_feedback = Some(Err(
                                    "Custom save folder must be a directory, not a file."
                                        .to_string(),
                                ));
                            } else {
                                self.config.game_saves.custom_root = Some(candidate);
                                self.save_custom_root_input = trimmed.to_string();
                                self.save_settings_feedback =
                                    Some(Ok("Updated custom save folder.".to_string()));
                                persist = true;
                                refresh_overview = true;
                            }
                        }
                    }
                    if ui
                        .add(theme::animated_button("Browse...", palette))
                        .clicked()
                        && !self.deterministic
                        && let Some(dir) = rfd::FileDialog::new()
                            .set_title("Select custom game save folder")
                            .pick_folder()
                    {
                        self.save_custom_root_input = dir.display().to_string();
                        self.config.game_saves.custom_root = Some(dir);
                        self.save_settings_feedback =
                            Some(Ok("Updated custom save folder.".to_string()));
                        persist = true;
                        refresh_overview = true;
                    }
                    if ui
                        .add_enabled(
                            self.config.game_saves.custom_root.is_some(),
                            theme::animated_button("Reset", palette),
                        )
                        .clicked()
                        && !self.deterministic
                    {
                        self.config.game_saves.custom_root = None;
                        self.save_custom_root_input.clear();
                        self.save_settings_feedback =
                            Some(Ok("Save folder reset to platform default.".to_string()));
                        persist = true;
                        refresh_overview = true;
                    }
                });
            });
        });

        ui.add_space(18.0);

        // Save Slots grouped card
        let slot_note = if session_active {
            "Locked while a title session is active"
        } else {
            "Default uses flat gamesave/; custom slots isolate under slots/<id>/"
        };
        section_heading(ui, palette, "Save Slots", Some(slot_note));

        grouped_card(ui, palette, |ui| {
            let slots_snapshot = self.config.game_saves.slots.clone();
            let active_id = self.config.game_saves.active_slot_id.clone();

            let mut select_slot_id: Option<String> = None;
            let mut duplicate_slot_id: Option<(String, String)> = None;
            let mut commit_rename: Option<(String, String)> = None;
            let mut cancel_rename = false;

            for (idx, slot) in slots_snapshot.iter().enumerate() {
                if idx > 0 {
                    row_hairline(ui, palette);
                }
                let is_active = slot.id == active_id;
                let is_default = slot.id == DEFAULT_SAVE_SLOT_ID;
                let is_renaming = self.save_rename_slot_id.as_deref() == Some(slot.id.as_str());

                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 8.0;
                    if is_active {
                        theme::pill_badge(
                            ui,
                            "ACTIVE",
                            palette.accent_soft_bg,
                            palette.accent_bright,
                            palette.accent,
                        );
                    } else {
                        let sel_btn = ui.add_enabled(
                            !session_active,
                            theme::animated_small_button("Select", palette),
                        );
                        if sel_btn.clicked() && !self.deterministic {
                            select_slot_id = Some(slot.id.clone());
                        }
                    }

                    if is_renaming {
                        text_input_with_menu(
                            ui,
                            palette,
                            &mut self.save_rename_label_input,
                            180.0,
                            "Slot display label",
                            false,
                        );
                        if ui
                            .add_enabled(
                                !session_active,
                                primary_button("Save name", palette).small(),
                            )
                            .clicked()
                            && !self.deterministic
                        {
                            commit_rename =
                                Some((slot.id.clone(), self.save_rename_label_input.clone()));
                        }
                        if ui
                            .add(theme::animated_small_button("Cancel", palette))
                            .clicked()
                        {
                            cancel_rename = true;
                        }
                    } else {
                        ui.label(
                            theme::text_body(&slot.label)
                                .strong()
                                .color(palette.text_primary),
                        );
                        inset_tag(ui, palette, &slot.id);
                        let layout_note = if is_default { "flat root" } else { "isolated" };
                        ui.label(
                            theme::text_caption(format!("· {layout_note}"))
                                .color(palette.text_muted),
                        );
                    }

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let can_delete =
                            !session_active && is_persistent && !is_default && !is_active;
                        let del_btn = ui.add_enabled(
                            can_delete,
                            theme::animated_danger_button("Delete", palette).small(),
                        );
                        let del_btn = if is_default {
                            del_btn.on_disabled_hover_text(
                                "The built-in default save slot cannot be deleted.",
                            )
                        } else if is_active {
                            del_btn.on_disabled_hover_text(
                                "Switch to another slot before deleting the active slot.",
                            )
                        } else if session_active {
                            del_btn.on_disabled_hover_text(
                                "Wait for active or shutting-down game sessions to finish before deleting save slots.",
                            )
                        } else if !is_persistent {
                            del_btn.on_disabled_hover_text(
                                "Enable persistent saves before deleting save slots and their on-disk files.",
                            )
                        } else {
                            del_btn
                        };
                        if del_btn.clicked() && !self.deterministic {
                            self.save_pending_delete_slot_id = Some(slot.id.clone());
                            self.save_settings_feedback = None;
                        }

                        let dup_btn = ui.add_enabled(
                            !session_active && is_persistent,
                            theme::animated_small_button("Duplicate", palette),
                        );
                        let dup_btn = if session_active {
                            dup_btn.on_disabled_hover_text(
                                "Wait for active or shutting-down game sessions to finish before duplicating save slots.",
                            )
                        } else if !is_persistent {
                            dup_btn.on_disabled_hover_text(
                                "Enable persistent saves before duplicating a save slot.",
                            )
                        } else {
                            dup_btn
                        };
                        if dup_btn.clicked() && !self.deterministic {
                            duplicate_slot_id =
                                Some((slot.id.clone(), format!("{} Copy", slot.label)));
                        }

                        if !is_renaming {
                            let ren_btn = ui.add_enabled(
                                !session_active,
                                theme::animated_small_button("Rename", palette),
                            );
                            if ren_btn.clicked() && !self.deterministic {
                                self.save_rename_slot_id = Some(slot.id.clone());
                                self.save_rename_label_input = slot.label.clone();
                                self.save_settings_feedback = None;
                            }
                        }
                    });
                });
            }

            if let Some(target_id) = select_slot_id {
                match select_active_save_slot(&mut self.config.game_saves, &target_id) {
                    Ok(()) => {
                        self.save_pending_delete_slot_id = None;
                        self.save_settings_feedback =
                            Some(Ok(format!("Active save slot set to '{target_id}'.")));
                        persist = true;
                        refresh_overview = true;
                    }
                    Err(err) => {
                        self.save_settings_feedback = Some(Err(err.to_string()));
                    }
                }
            }

            if let Some((slot_id, new_label)) = commit_rename {
                match rename_save_slot(&mut self.config.game_saves, &slot_id, &new_label) {
                    Ok(updated) => {
                        self.save_rename_slot_id = None;
                        self.save_rename_label_input.clear();
                        self.save_settings_feedback = Some(Ok(format!(
                            "Renamed slot '{}' to '{}' (folder ID unchanged).",
                            updated.id, updated.label
                        )));
                        persist = true;
                    }
                    Err(err) => {
                        self.save_settings_feedback = Some(Err(err.to_string()));
                    }
                }
            } else if cancel_rename {
                self.save_rename_slot_id = None;
                self.save_rename_label_input.clear();
            }

            if let Some((src_id, new_label)) = duplicate_slot_id {
                match duplicate_save_slot(
                    &mut self.config.game_saves,
                    loc.root(),
                    &src_id,
                    &new_label,
                ) {
                    Ok(created) => {
                        self.save_settings_feedback = Some(Ok(format!(
                            "Duplicated slot '{src_id}' -> '{}' [{}].",
                            created.label, created.id
                        )));
                        persist = true;
                        refresh_overview = true;
                    }
                    Err(err) => {
                        self.save_settings_feedback = Some(Err(err.to_string()));
                    }
                }
            }

            // Inline delete confirmation for custom slots
            if let Some(pending_del_id) = self.save_pending_delete_slot_id.clone() {
                if session_active || !is_persistent {
                    self.save_pending_delete_slot_id = None;
                } else if let Some(slot_entry) = self
                    .config
                    .game_saves
                    .slots
                    .iter()
                    .find(|s| s.id == pending_del_id)
                    .cloned()
                {
                    ui.add_space(8.0);
                    egui::Frame::NONE
                        .fill(palette.badge_err_bg)
                        .stroke(Stroke::new(1.0, palette.danger))
                        .corner_radius(CornerRadius::same(7))
                        .inner_margin(Margin::symmetric(10, 7))
                        .show(ui, |ui| {
                            ui.set_min_width(ui.available_width());
                            ui.horizontal_wrapped(|ui| {
                                ui.label(
                                    theme::text_caption(format!(
                                        "Delete slot '{}' [{}] and permanently remove its isolated save files?",
                                        slot_entry.label, slot_entry.id
                                    ))
                                    .color(palette.text_primary),
                                );
                                if ui
                                    .add(
                                        theme::animated_danger_button("Confirm delete", palette)
                                            .small(),
                                    )
                                    .clicked()
                                    && !self.deterministic
                                {
                                    let disk_res = match loc.root() {
                                        Some(root) => delete_save_slot_data(root, &slot_entry.id),
                                        None => Ok(false),
                                    };
                                    match disk_res {
                                        Ok(_) => match delete_save_slot(
                                            &mut self.config.game_saves,
                                            &slot_entry.id,
                                        ) {
                                            Ok(removed) => {
                                                self.save_pending_delete_slot_id = None;
                                                if self.save_rename_slot_id.as_deref()
                                                    == Some(removed.id.as_str())
                                                {
                                                    self.save_rename_slot_id = None;
                                                }
                                                self.save_settings_feedback = Some(Ok(format!(
                                                    "Deleted save slot '{}' [{}].",
                                                    removed.label, removed.id
                                                )));
                                                persist = true;
                                                refresh_overview = true;
                                            }
                                            Err(err) => {
                                                self.save_pending_delete_slot_id = None;
                                                self.save_settings_feedback =
                                                    Some(Err(err.to_string()));
                                            }
                                        },
                                        Err(err) => {
                                            self.save_pending_delete_slot_id = None;
                                            self.save_settings_feedback =
                                                Some(Err(err.to_string()));
                                        }
                                    }
                                }
                                if ui
                                    .add(theme::animated_small_button("Cancel", palette))
                                    .clicked()
                                {
                                    self.save_pending_delete_slot_id = None;
                                }
                            });
                        });
                } else {
                    self.save_pending_delete_slot_id = None;
                }
            }

            row_hairline(ui, palette);

            // Create / duplicate active slot input row
            ui.add_enabled_ui(!session_active, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing.x = 8.0;
                    text_input_with_menu(
                        ui,
                        palette,
                        &mut self.save_new_slot_label,
                        260.0,
                        "New slot label (e.g. Challenge Run)...",
                        false,
                    );
                    if ui
                        .add(theme::animated_button("+ Create slot", palette))
                        .clicked()
                        && !self.deterministic
                    {
                        let label = self.save_new_slot_label.clone();
                        match create_save_slot(&mut self.config.game_saves, &label) {
                            Ok(created) => {
                                self.save_new_slot_label.clear();
                                self.save_settings_feedback = Some(Ok(format!(
                                    "Created save slot '{}' [{}].",
                                    created.label, created.id
                                )));
                                persist = true;
                                refresh_overview = true;
                            }
                            Err(err) => {
                                self.save_settings_feedback = Some(Err(err.to_string()));
                            }
                        }
                    }
                    let dup_active_btn = ui.add_enabled(
                        is_persistent,
                        theme::animated_button("Duplicate active", palette),
                    );
                    let dup_active_btn = if !is_persistent {
                        dup_active_btn.on_disabled_hover_text(
                            "Enable persistent saves before duplicating a save slot.",
                        )
                    } else {
                        dup_active_btn
                    };
                    if dup_active_btn.clicked() && !self.deterministic {
                        let src_id = self.config.game_saves.active_slot_id.clone();
                        let active_label = self
                            .config
                            .game_saves
                            .slots
                            .iter()
                            .find(|s| s.id == src_id)
                            .map_or("Default", |s| s.label.as_str())
                            .to_string();
                        let raw_label = self.save_new_slot_label.trim();
                        let dup_label = if raw_label.is_empty() {
                            format!("{active_label} Copy")
                        } else {
                            raw_label.to_string()
                        };
                        match duplicate_save_slot(
                            &mut self.config.game_saves,
                            loc.root(),
                            &src_id,
                            &dup_label,
                        ) {
                            Ok(created) => {
                                self.save_new_slot_label.clear();
                                self.save_settings_feedback = Some(Ok(format!(
                                    "Duplicated active slot '{src_id}' -> '{}' [{}].",
                                    created.label, created.id
                                )));
                                persist = true;
                                refresh_overview = true;
                            }
                            Err(err) => {
                                self.save_settings_feedback = Some(Err(err.to_string()));
                            }
                        }
                    }
                });
            });

            if let Some(feedback) = &self.save_settings_feedback {
                ui.add_space(6.0);
                let (msg, color) = match feedback {
                    Ok(s) => (s.as_str(), palette.accent_bright),
                    Err(e) => (e.as_str(), palette.danger),
                };
                ui.label(theme::text_caption(msg).color(color));
            }
        });

        if persist && !self.deterministic {
            self.persist_config();
        }
        if refresh_overview && !self.deterministic {
            self.refresh_save_overview();
        }
    }

    // -------------------------------------------------------------------------
    // Section 4: Graphics & GPU
    // -------------------------------------------------------------------------
    fn render_graphics_section(&mut self, ui: &mut Ui, palette: &ThemePalette) {
        ui.horizontal(|ui| {
            ui.label(
                theme::text_body("Gantry Vulkan 1.3 Adapters")
                    .strong()
                    .color(palette.text_primary),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui
                    .add_enabled(
                        !self.smoke_running,
                        primary_button(
                            if self.smoke_running {
                                "Running self-test..."
                            } else {
                                "Run validation self-test"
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

        ui.add_space(8.0);

        if self.smoke_running || self.devices_probing {
            grouped_card(ui, palette, |ui| {
                let status_txt = if self.smoke_running {
                    "Running Gantry Vulkan 1.3 compute shader & validation self-test..."
                } else {
                    "Probing Vulkan 1.3 physical devices via Gantry VkHost..."
                };
                ui.horizontal(|ui| {
                    ui.add(
                        ProgressBar::new(0.65)
                            .desired_width(220.0)
                            .desired_height(8.0)
                            .fill(palette.accent)
                            .animate(!self.deterministic),
                    );
                    ui.label(theme::text_caption(status_txt).color(palette.text_secondary));
                });
            });
            ui.add_space(10.0);
        }

        if self.devices.is_empty() {
            grouped_card(ui, palette, |ui| {
                ui.label(
                    theme::text_caption(if self.devices_probing {
                        "Probing Vulkan 1.3 physical devices via Gantry VkHost..."
                    } else {
                        "No Vulkan 1.3 adapters detected on this host."
                    })
                    .color(palette.text_muted),
                );
            });
        } else {
            let mut select_device: Option<usize> = None;
            for dev in &self.devices {
                let selected = self.config.selected_device == dev.index;
                let frame = if selected {
                    theme::accent_card_frame(palette)
                } else {
                    theme::card_frame(palette)
                };
                frame.inner_margin(Margin::symmetric(16, 12)).show(ui, |ui| {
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
                            theme::text_body(&dev.name)
                                .strong()
                                .color(palette.text_primary),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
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
                        });
                    });
                    ui.add_space(6.0);
                    let mem_label = if dev.memory_budget_mib > 0 {
                        format!("{} MiB VRAM budget", dev.memory_budget_mib)
                    } else if dev.unified_memory {
                        "Unified memory".to_string()
                    } else {
                        "Device-local memory".to_string()
                    };
                    ui.label(
                        theme::text_mono_caption(format!(
                            "Vulkan {}.{} · PCI {:04x}:{:04x} · {} · Timeline fences: {} · Dynamic rendering: {}",
                            dev.api_version.0,
                            dev.api_version.1,
                            dev.vendor_id,
                            dev.device_id,
                            mem_label,
                            if dev.timeline_fences { "yes" } else { "no" },
                            if dev.dynamic_rendering { "yes" } else { "no" },
                        ))
                        .color(palette.text_secondary),
                    );
                });
                ui.add_space(8.0);
            }
            if let Some(dev_idx) = select_device {
                self.config.selected_device = dev_idx;
                if !self.deterministic {
                    self.persist_config();
                }
            }
        }

        if let Some(res) = &self.smoke_status {
            ui.add_space(10.0);
            section_heading(ui, palette, "Validation Self-Test Result", None);
            match res {
                Ok(report) => {
                    egui::Frame::NONE
                        .fill(palette.accent_soft_bg)
                        .stroke(Stroke::new(
                            1.0,
                            palette.accent.lerp_to_gamma(palette.border_subtle, 0.30),
                        ))
                        .corner_radius(CornerRadius::same(10))
                        .inner_margin(Margin::symmetric(16, 12))
                        .show(ui, |ui| {
                            ui.set_min_width(ui.available_width());
                            ui.horizontal_wrapped(|ui| {
                                theme::pill_badge(
                                    ui,
                                    "PASS",
                                    palette.bg_canvas,
                                    palette.accent_bright,
                                    palette.accent,
                                );
                                ui.label(
                                    theme::text_body(&report.adapter_name)
                                        .strong()
                                        .color(palette.text_primary),
                                );
                            });
                            ui.add_space(6.0);
                            ui.label(
                                theme::text_mono_caption(format!(
                                    "{} · {} · {} · {:.2} ms",
                                    format_count(
                                        report.lanes as u64,
                                        "compute lane",
                                        "compute lanes"
                                    ),
                                    format_count(
                                        report.spirv_words as u64,
                                        "SPIR-V word",
                                        "SPIR-V words"
                                    ),
                                    format_count(
                                        report.validation_errors as u64,
                                        "validation error",
                                        "validation errors"
                                    ),
                                    report.elapsed_ms
                                ))
                                .color(palette.text_secondary),
                            );
                        });
                }
                Err(err) => {
                    egui::Frame::NONE
                        .fill(palette.badge_err_bg)
                        .stroke(Stroke::new(1.0, palette.danger))
                        .corner_radius(CornerRadius::same(10))
                        .inner_margin(Margin::symmetric(16, 12))
                        .show(ui, |ui| {
                            ui.set_min_width(ui.available_width());
                            ui.horizontal_wrapped(|ui| {
                                theme::pill_badge(
                                    ui,
                                    "FAILED",
                                    palette.bg_canvas,
                                    palette.danger,
                                    palette.danger,
                                );
                                ui.label(
                                    theme::text_caption(format!(
                                        "Vulkan validation self-test failed: {err}"
                                    ))
                                    .color(palette.danger),
                                );
                            });
                        });
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // Section 5: Upscaling
    // -------------------------------------------------------------------------
    fn render_upscaling_section(&mut self, ui: &mut Ui, palette: &ThemePalette) {
        let selected_dev = self
            .devices
            .get(self.config.selected_device)
            .or_else(|| self.devices.first());
        let active_adapter = selected_dev
            .map(|d| d.name.as_str())
            .unwrap_or("Vulkan 1.3 adapter");
        let (_, fsr4_badge) = if self.deterministic {
            Fsr4Tier::classify(active_adapter)
        } else if let Some(dev) = selected_dev {
            Fsr4Tier::classify_with_pci(&dev.name, dev.vendor_id, dev.device_id)
        } else {
            Fsr4Tier::classify(active_adapter)
        };

        let (sdk_ok, sdk_label) = if self.deterministic {
            (self.ffx_probe.is_available(), self.ffx_probe.summary())
        } else {
            (
                self.ffx_probe.api_2x_ready(),
                self.ffx_probe.live_ffi_summary(),
            )
        };

        section_heading(ui, palette, "FidelityFX SDK Status", None);
        grouped_card(ui, palette, |ui| {
            ui.horizontal_wrapped(|ui| {
                theme::pill_badge(
                    ui,
                    &fsr4_badge,
                    palette.accent_soft_bg,
                    palette.accent_soft,
                    palette.border,
                );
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
                    if sdk_ok {
                        palette.border
                    } else {
                        palette.badge_warn_border
                    },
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
        });

        ui.add_space(18.0);

        section_heading(ui, palette, "Super Resolution & Frame Pacing", None);
        grouped_card(ui, palette, |ui| {
            // Backend
            ui.label(
                theme::text_body("Upscaling backend")
                    .strong()
                    .color(palette.text_primary),
            );
            ui.label(
                theme::text_caption("Select temporal upscaling pipeline for title presentation")
                    .color(palette.text_muted),
            );
            ui.add_space(6.0);
            theme::segmented_frame(palette).show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing.x = 2.0;
                    for backend in UpscalerBackend::ALL {
                        let selected = self.config.upscaler_backend == backend;
                        if ui
                            .add(
                                theme::animated_segment_button(backend.label(), selected, palette)
                                    .small(),
                            )
                            .clicked()
                            && !self.deterministic
                        {
                            self.config.upscaler_backend = backend;
                            self.persist_config();
                        }
                    }
                });
            });

            row_hairline(ui, palette);

            // Quality
            ui.label(
                theme::text_body("Quality preset")
                    .strong()
                    .color(palette.text_primary),
            );
            ui.label(
                theme::text_caption(
                    "Internal render resolution ratio before spatial/temporal upscale",
                )
                .color(palette.text_muted),
            );
            ui.add_space(6.0);
            theme::segmented_frame(palette).show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing.x = 2.0;
                    for quality in UpscalerQuality::ALL {
                        let selected = self.config.upscaler_quality == quality;
                        if ui
                            .add(
                                theme::animated_segment_button(quality.label(), selected, palette)
                                    .small(),
                            )
                            .clicked()
                            && !self.deterministic
                        {
                            self.config.upscaler_quality = quality;
                            self.persist_config();
                        }
                    }
                });
            });

            row_hairline(ui, palette);

            // Sharpness slider
            let mut sharpness_changed = false;
            setting_row(
                ui,
                palette,
                "RCAS sharpness",
                "Post-upscale contrast adaptive sharpening strength",
                210.0,
                |ui| {
                    if ui
                        .add(
                            egui::Slider::new(&mut self.config.upscaler_sharpness, 0.0..=1.0)
                                .fixed_decimals(2),
                        )
                        .changed()
                    {
                        sharpness_changed = true;
                    }
                },
            );
            if sharpness_changed && !self.deterministic {
                self.persist_config();
            }

            row_hairline(ui, palette);

            // Frame gen toggle switch
            setting_row(
                ui,
                palette,
                "FSR 3.1.5 optical flow frame generation",
                "Generate intermediate frames via FidelityFX optical flow when supported",
                56.0,
                |ui| {
                    if theme::toggle_switch(ui, &mut self.config.frame_gen_enabled, palette)
                        .changed()
                        && !self.deterministic
                    {
                        self.persist_config();
                    }
                },
            );

            row_hairline(ui, palette);

            // Frame pacing
            ui.label(
                theme::text_body("Frame pacing")
                    .strong()
                    .color(palette.text_primary),
            );
            ui.label(
                theme::text_caption(
                    "Host frame rate cap applied to active and newly launched sessions",
                )
                .color(palette.text_muted),
            );
            ui.add_space(6.0);
            theme::segmented_frame(palette).show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing.x = 2.0;
                    for cap in FrameCapMode::ALL {
                        let selected = self.config.frame_cap_mode == cap;
                        if ui
                            .add(
                                theme::animated_segment_button(cap.label(), selected, palette)
                                    .small(),
                            )
                            .clicked()
                            && !self.deterministic
                        {
                            self.config.frame_cap_mode = cap;
                            for win in &self.title_windows {
                                win.session.set_frame_cap(cap);
                            }
                            self.persist_config();
                        }
                    }
                });
            });
        });
    }

    // -------------------------------------------------------------------------
    // Section 6: Shader Cache
    // -------------------------------------------------------------------------
    pub(super) fn effective_gui_cache_paths(&self) -> (Option<PathBuf>, Option<PathBuf>) {
        crate::pipeline_cache::resolve_gui_cache_paths(
            self.config.shader_cache_enabled,
            self.pipeline_cache_path.clone(),
            self.shader_cache_path.clone(),
        )
    }

    pub(super) fn refresh_shader_cache_snapshot(&mut self) {
        let (pc, sc) = self.effective_gui_cache_paths();
        self.shader_cache_snapshot =
            crate::pipeline_cache::inspect_disk_caches(pc.as_deref(), sc.as_deref());
    }

    fn render_shader_cache_section(&mut self, ui: &mut Ui, palette: &ThemePalette) {
        let session_active = !self.title_windows.is_empty();
        let status_note = if self.config.shader_cache_enabled {
            "Enabled"
        } else {
            "Disabled"
        };
        section_heading(
            ui,
            palette,
            "Disk Shader & Pipeline Cache",
            Some(status_note),
        );

        grouped_card(ui, palette, |ui| {
            // Row 1: Persist toggle switch
            let mut enabled = self.config.shader_cache_enabled;
            let mut toggle_changed = false;
            setting_row(
                ui,
                palette,
                "Persist SPIR-V & Vulkan pipeline cache",
                "Cache translated SPIR-V modules and driver pipeline binaries to minimize compilation stutter",
                56.0,
                |ui| {
                    if theme::toggle_switch(ui, &mut enabled, palette).changed() {
                        toggle_changed = true;
                    }
                },
            );
            if toggle_changed && !self.deterministic {
                self.config.shader_cache_enabled = enabled;
                self.persist_config();
                self.refresh_shader_cache_snapshot();
            }

            row_hairline(ui, palette);

            // Row 2: Vulkan pipeline cache path & size
            let snap = &self.shader_cache_snapshot;
            let (pc_path_text, pc_size_text) = match &snap.pipeline_path {
                Some(p) => (
                    p.display().to_string(),
                    crate::pipeline_cache::format_bytes_human(snap.pipeline_bytes),
                ),
                None => ("Inactive".to_string(), "—".to_string()),
            };
            tabular_kv_row(
                ui,
                palette,
                "Vulkan pipeline cache",
                &pc_path_text,
                &pc_size_text,
            );

            row_hairline(ui, palette);

            // Row 3: SPIR-V shader cache path, entry count & size
            let (sc_path_text, sc_size_text) = match &snap.shader_path {
                Some(p) => {
                    let entries_note = match (snap.shader_entries, snap.shader_matches_build) {
                        (Some(count), Some(true)) => {
                            format!(" · {}", format_count(count as u64, "entry", "entries"))
                        }
                        (Some(count), Some(false)) => format!(
                            " · {} (stale build fingerprint)",
                            format_count(count as u64, "entry", "entries")
                        ),
                        _ => String::new(),
                    };
                    (
                        format!("{}{entries_note}", p.display()),
                        crate::pipeline_cache::format_bytes_human(snap.shader_bytes),
                    )
                }
                None => ("Inactive".to_string(), "—".to_string()),
            };
            tabular_kv_row(
                ui,
                palette,
                "SPIR-V shader cache",
                &sc_path_text,
                &sc_size_text,
            );

            row_hairline(ui, palette);

            // Row 4: Clear button with active-session guard
            let clear_desc = self.shader_cache_feedback.clone().unwrap_or_else(|| {
                "Delete cached SPIR-V and pipeline binaries to force fresh compilation on next launch"
                    .to_string()
            });
            let mut clear_clicked = false;
            setting_row(ui, palette, "Cache maintenance", &clear_desc, 220.0, |ui| {
                let clear_btn = ui.add_enabled(
                    !session_active,
                    theme::animated_danger_button("Clear shader & pipeline cache", palette),
                );
                let clear_btn = if session_active {
                    clear_btn.on_disabled_hover_text(
                        "Stop active game sessions before clearing the shader and pipeline caches.",
                    )
                } else {
                    clear_btn
                };
                if clear_btn.clicked() {
                    clear_clicked = true;
                }
            });
            if clear_clicked && !self.deterministic {
                let (pc, sc) = crate::pipeline_cache::resolve_gui_cache_paths(
                    true,
                    self.pipeline_cache_path.clone(),
                    self.shader_cache_path.clone(),
                );
                match crate::pipeline_cache::clear_disk_caches(pc.as_deref(), sc.as_deref()) {
                    Ok((files, bytes)) => {
                        self.shader_cache_feedback = Some(format!(
                            "Cleared shader and pipeline caches ({}, {}).",
                            format_count(files as u64, "file", "files"),
                            crate::pipeline_cache::format_bytes_human(bytes)
                        ));
                    }
                    Err(err) => {
                        self.shader_cache_feedback = Some(format!("Failed to clear caches: {err}"));
                    }
                }
                self.refresh_shader_cache_snapshot();
            }
        });
    }

    // -------------------------------------------------------------------------
    // Section 7: Window & Audio
    // -------------------------------------------------------------------------
    fn render_window_audio_section(&mut self, ui: &mut Ui, palette: &ThemePalette) {
        let mut changed = false;

        section_heading(ui, palette, "Game Window & Overlay", None);
        grouped_card(ui, palette, |ui| {
            // Borderless fullscreen
            let mut fs_changed = false;
            setting_row(
                ui,
                palette,
                "Borderless fullscreen",
                "Open title windows in borderless fullscreen (toggle live with Alt+Enter or F11)",
                56.0,
                |ui| {
                    if theme::toggle_switch(
                        ui,
                        &mut self.config.game_window.borderless_fullscreen,
                        palette,
                    )
                    .changed()
                    {
                        fs_changed = true;
                    }
                },
            );
            if fs_changed {
                for win in &mut self.title_windows {
                    win.game_window.fullscreen = self.config.game_window.borderless_fullscreen;
                }
                changed = true;
            }

            row_hairline(ui, palette);

            // Preserve aspect ratio
            setting_row(
                ui,
                palette,
                "Preserve aspect ratio",
                "Letterbox the viewport to maintain native 16:9 presentation",
                56.0,
                |ui| {
                    if theme::toggle_switch(
                        ui,
                        &mut self.config.game_window.preserve_aspect_ratio,
                        palette,
                    )
                    .changed()
                    {
                        changed = true;
                    }
                },
            );

            row_hairline(ui, palette);

            // Shader compilation indicator
            setting_row(
                ui,
                palette,
                "Shader compilation indicator",
                "Show a compact in-game indicator while new shaders compile (startup screen always shows)",
                56.0,
                |ui| {
                    if theme::toggle_switch(
                        ui,
                        &mut self.config.game_window.show_compilation_indicator,
                        palette,
                    )
                    .changed()
                    {
                        changed = true;
                    }
                },
            );

            row_hairline(ui, palette);

            // Always on top
            let mut aot_changed = false;
            setting_row(
                ui,
                palette,
                "Always on top",
                "Keep popped-out title windows pinned above other desktop windows",
                56.0,
                |ui| {
                    if theme::toggle_switch(ui, &mut self.config.game_window.always_on_top, palette)
                        .changed()
                    {
                        aot_changed = true;
                    }
                },
            );
            if aot_changed {
                for win in &mut self.title_windows {
                    win.game_window.always_on_top = self.config.game_window.always_on_top;
                }
                changed = true;
            }

            row_hairline(ui, palette);

            // Performance HUD (F3)
            setting_row(
                ui,
                palette,
                "Performance HUD (F3)",
                "Telemetry density shown inside active title viewports",
                260.0,
                |ui| {
                    theme::segmented_frame(palette).show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 2.0;
                            for level in PerfOverlayLevel::ALL {
                                let selected = self.config.game_window.perf_overlay == level;
                                if ui
                                    .add(
                                        theme::animated_segment_button(
                                            level.label(),
                                            selected,
                                            palette,
                                        )
                                        .small(),
                                    )
                                    .clicked()
                                    && !selected
                                {
                                    self.config.game_window.perf_overlay = level;
                                    changed = true;
                                }
                            }
                        });
                    });
                },
            );
        });

        ui.add_space(18.0);

        section_heading(ui, palette, "Audio Output", None);
        grouped_card(ui, palette, |ui| {
            let mut mute_changed = false;
            setting_row(
                ui,
                palette,
                "Mute audio",
                "Silence host audio output across all running sessions",
                56.0,
                |ui| {
                    if theme::toggle_switch(ui, &mut self.config.game_window.audio_muted, palette)
                        .changed()
                    {
                        mute_changed = true;
                    }
                },
            );
            if mute_changed {
                for win in &self.title_windows {
                    win.session
                        .set_audio_muted(self.config.game_window.audio_muted);
                }
                changed = true;
            }

            row_hairline(ui, palette);

            let mut vol_pct = (self.config.game_window.audio_volume * 100.0)
                .round()
                .clamp(0.0, 100.0);
            let mut vol_changed = false;
            setting_row(
                ui,
                palette,
                "Master volume",
                "Global host gain applied to emulated XAudio2 output",
                220.0,
                |ui| {
                    if ui
                        .add(egui::Slider::new(&mut vol_pct, 0.0..=100.0).suffix("%"))
                        .changed()
                    {
                        vol_changed = true;
                    }
                },
            );
            if vol_changed {
                let vol = (vol_pct / 100.0).clamp(0.0, 1.0);
                self.config.game_window.audio_volume = vol;
                for win in &self.title_windows {
                    win.session.set_audio_volume(vol);
                }
                changed = true;
            }
        });

        ui.add_space(18.0);

        section_heading(ui, palette, "Mouse Capture", None);
        grouped_card(ui, palette, |ui| {
            setting_row(
                ui,
                palette,
                "Mouse capture on click",
                "Lock cursor inside the title window when clicking the viewport",
                56.0,
                |ui| {
                    if theme::toggle_switch(ui, &mut self.config.game_window.mouse_capture, palette)
                        .changed()
                    {
                        changed = true;
                    }
                },
            );

            row_hairline(ui, palette);

            let mut new_release_sc: Option<MouseReleaseShortcut> = None;
            setting_row(
                ui,
                palette,
                "Release shortcut",
                "Key combination that releases captured cursor input",
                280.0,
                |ui| {
                    theme::segmented_frame(palette).show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 2.0;
                            for sc in MouseReleaseShortcut::ALL {
                                let selected = self.config.game_window.mouse_release_shortcut == sc;
                                if ui
                                    .add(
                                        theme::animated_segment_button(
                                            sc.label(),
                                            selected,
                                            palette,
                                        )
                                        .small(),
                                    )
                                    .clicked()
                                    && !selected
                                {
                                    new_release_sc = Some(sc);
                                }
                            }
                        });
                    });
                },
            );

            if let Some(sc) = new_release_sc {
                self.config.game_window.mouse_release_shortcut = sc;
                let cleared = self.config.game_window.input_mapping.normalize(sc);
                if !cleared.is_empty() {
                    let names = cleared
                        .iter()
                        .map(|s| s.label())
                        .collect::<Vec<_>>()
                        .join(", ");
                    let binding_word = if cleared.len() == 1 {
                        "binding"
                    } else {
                        "bindings"
                    };
                    self.controls_feedback = Some(Err(format!(
                        "Cleared conflicting {binding_word} for {}: {names}.",
                        sc.label()
                    )));
                }
                changed = true;
            }
        });

        if changed && !self.deterministic {
            self.persist_config();
        }
    }

    // -------------------------------------------------------------------------
    // Section 8: Controls
    // -------------------------------------------------------------------------
    fn render_controls_section(&mut self, ui: &mut Ui, palette: &ThemePalette) {
        let release_shortcut = self.config.game_window.mouse_release_shortcut;
        let mut persist = false;
        let mut captured_this_frame = false;

        // Capture the next physical key press while a slot is waiting to be rebound.
        if let Some(target_slot) = self.capturing_control {
            let pressed_key = ui.ctx().input(|i| {
                i.events.iter().find_map(|ev| match ev {
                    egui::Event::Key {
                        key,
                        pressed: true,
                        repeat: false,
                        ..
                    } => Some(*key),
                    _ => None,
                })
            });
            if let Some(egui_key) = pressed_key {
                self.capturing_control = None;
                captured_this_frame = true;
                if let Some(focused_id) = ui.ctx().memory(|m| m.focused()) {
                    ui.ctx().memory_mut(|m| m.surrender_focus(focused_id));
                }
                match BindableKey::from_egui_key(egui_key) {
                    None => {
                        self.controls_feedback = Some(Err(format!(
                            "Key \"{}\" is not supported for controller bindings.",
                            egui_key.name()
                        )));
                    }
                    Some(bk) => {
                        if let Some(reason) = reserved_hotkey_reason(bk, release_shortcut) {
                            self.controls_feedback =
                                Some(Err(format!("{} is reserved for {reason}.", bk.label())));
                        } else {
                            let displaced = self
                                .config
                                .game_window
                                .input_mapping
                                .rebind_slot(target_slot, bk);
                            self.controls_feedback = displaced.map(|old| {
                                Ok(format!(
                                    "Moved {} from {} to {} ({} is now unbound).",
                                    bk.label(),
                                    old.label(),
                                    target_slot.label(),
                                    old.label()
                                ))
                            });
                            persist = true;
                        }
                    }
                }
            }
        }

        // Preset selector header card
        ui.horizontal(|ui| {
            ui.label(
                theme::text_body("Controller Preset")
                    .strong()
                    .color(palette.text_primary),
            );
            theme::pill_badge(
                ui,
                self.config.game_window.input_mapping.preset.label(),
                palette.accent_soft_bg,
                palette.accent_soft,
                palette.border,
            );
            let unbound_count = self
                .config
                .game_window
                .input_mapping
                .unbound_primary_count();
            if unbound_count > 0 {
                theme::pill_badge(
                    ui,
                    &format!("{unbound_count} UNBOUND"),
                    palette.badge_warn_bg,
                    palette.badge_warn_fg,
                    palette.badge_warn_border,
                );
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui
                    .add(theme::animated_button("Reset to Defaults", palette))
                    .clicked()
                {
                    self.config.game_window.input_mapping = InputMapping::default();
                    self.capturing_control = None;
                    self.controls_feedback = None;
                    persist = true;
                }
            });
        });
        ui.add_space(6.0);

        grouped_card(ui, palette, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    theme::text_caption("Keyboard layout preset:").color(palette.text_secondary),
                );
                theme::segmented_frame(palette).show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 2.0;
                        for preset in InputPreset::SELECTABLE {
                            let selected = self.config.game_window.input_mapping.preset == preset;
                            if ui
                                .add(
                                    theme::animated_segment_button(
                                        preset.label(),
                                        selected,
                                        palette,
                                    )
                                    .small(),
                                )
                                .clicked()
                            {
                                self.config.game_window.input_mapping.apply_preset(preset);
                                self.capturing_control = None;
                                self.controls_feedback = None;
                                persist = true;
                            }
                        }
                    });
                });
                if self.config.game_window.input_mapping.preset == InputPreset::Custom {
                    theme::pill_badge(
                        ui,
                        "Custom",
                        palette.badge_warn_bg,
                        palette.badge_warn_fg,
                        palette.badge_warn_border,
                    );
                }
            });

            if let Some(feedback) = &self.controls_feedback {
                ui.add_space(6.0);
                let (msg, color) = match feedback {
                    Ok(s) => (s.as_str(), palette.accent_bright),
                    Err(e) => (e.as_str(), palette.badge_warn_fg),
                };
                ui.label(theme::text_caption(msg).color(color));
            }
        });

        ui.add_space(16.0);

        const GROUPS: &[(&str, &[ControlSlot])] = &[
            (
                "Face & Menu",
                &[
                    ControlSlot::A,
                    ControlSlot::AAlt,
                    ControlSlot::B,
                    ControlSlot::X,
                    ControlSlot::Y,
                    ControlSlot::Menu,
                    ControlSlot::View,
                ],
            ),
            (
                "Shoulders, Triggers & Stick Clicks",
                &[
                    ControlSlot::LeftBumper,
                    ControlSlot::RightBumper,
                    ControlSlot::LeftTrigger,
                    ControlSlot::RightTrigger,
                    ControlSlot::LeftThumb,
                    ControlSlot::RightThumb,
                ],
            ),
            (
                "D-Pad",
                &[
                    ControlSlot::DpadUp,
                    ControlSlot::DpadDown,
                    ControlSlot::DpadLeft,
                    ControlSlot::DpadRight,
                ],
            ),
            (
                "Left Stick",
                &[
                    ControlSlot::LeftStickUp,
                    ControlSlot::LeftStickDown,
                    ControlSlot::LeftStickLeft,
                    ControlSlot::LeftStickRight,
                ],
            ),
            (
                "Right Stick",
                &[
                    ControlSlot::RightStickUp,
                    ControlSlot::RightStickDown,
                    ControlSlot::RightStickLeft,
                    ControlSlot::RightStickRight,
                ],
            ),
        ];

        for (group_idx, (group_title, slots)) in GROUPS.iter().enumerate() {
            section_heading(ui, palette, group_title, None);
            grouped_card(ui, palette, |ui| {
                egui::Grid::new(("nyxia_settings_controls_grid", group_idx))
                    .num_columns(4)
                    .spacing([14.0, 6.0])
                    .min_col_width(64.0)
                    .show(ui, |ui| {
                        for &slot in *slots {
                            let bound = self.config.game_window.input_mapping.get_slot(slot);
                            let capturing = self.capturing_control == Some(slot);
                            ui.label(theme::text_body(slot.label()).color(palette.text_primary));
                            let btn_label = if capturing {
                                "Press key...".to_string()
                            } else {
                                bound.map_or("Unbound", BindableKey::label).to_string()
                            };
                            let btn = if capturing {
                                primary_button(&btn_label, palette)
                                    .small()
                                    .min_size(Vec2::new(82.0, 22.0))
                            } else {
                                theme::animated_button(&btn_label, palette)
                                    .small()
                                    .min_size(Vec2::new(82.0, 22.0))
                            };
                            if ui.add(btn).clicked() && !captured_this_frame {
                                self.capturing_control = if capturing { None } else { Some(slot) };
                                self.controls_feedback = None;
                            }
                            if capturing {
                                if ui
                                    .add(theme::animated_small_button("Cancel", palette))
                                    .clicked()
                                {
                                    self.capturing_control = None;
                                }
                                ui.label(
                                    theme::text_caption("Waiting for key...")
                                        .color(palette.accent_bright),
                                );
                            } else if let Some(bk) = bound {
                                if ui
                                    .add(theme::animated_ghost_button("Clear", palette).small())
                                    .clicked()
                                {
                                    self.config.game_window.input_mapping.clear_slot(slot);
                                    self.controls_feedback = None;
                                    persist = true;
                                }
                                if let Some(reason) = reserved_hotkey_reason(bk, release_shortcut) {
                                    theme::pill_badge(
                                        ui,
                                        &format!("CONFLICT: {reason}"),
                                        palette.badge_err_bg,
                                        palette.danger,
                                        palette.danger,
                                    );
                                } else if let Some(note) =
                                    contextual_hotkey_note(bk, release_shortcut)
                                {
                                    ui.label(theme::text_caption(note).color(palette.text_muted));
                                } else {
                                    ui.label("");
                                }
                            } else {
                                ui.label("");
                                if slot != ControlSlot::AAlt {
                                    theme::pill_badge(
                                        ui,
                                        "UNBOUND",
                                        palette.badge_warn_bg,
                                        palette.badge_warn_fg,
                                        palette.badge_warn_border,
                                    );
                                } else {
                                    ui.label("");
                                }
                            }
                            ui.end_row();
                        }
                    });
            });
            ui.add_space(12.0);
        }

        ui.label(
            theme::text_caption(format!(
                "Reserved hotkeys: F3 (Performance HUD) · F11 (Fullscreen) · F12 (Screenshot) · {} (Mouse release). Shift+Tab, Alt+Enter, and Esc (when the overlay is open) stay guarded automatically. Mouse look is planned for a follow-up update.",
                release_shortcut.label()
            ))
            .color(palette.text_muted),
        );

        if persist && !self.deterministic {
            self.persist_config();
        }
    }

    // -------------------------------------------------------------------------
    // Section 9: Profile & Updates
    // -------------------------------------------------------------------------
    fn render_profile_updates_section(&mut self, ui: &mut Ui, palette: &ThemePalette) {
        ui.horizontal(|ui| {
            ui.label(
                theme::text_body("Offline User Profile")
                    .strong()
                    .color(palette.text_primary),
            );
            theme::pill_badge(
                ui,
                "OFFLINE",
                palette.accent_soft_bg,
                palette.accent_soft,
                palette.border,
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui
                    .add(theme::animated_button("Reset to Nyxia User", palette))
                    .clicked()
                {
                    self.config.user_profile = UserProfileConfig::default();
                    if !self.deterministic {
                        self.persist_config();
                    }
                }
            });
        });
        ui.add_space(6.0);

        grouped_card(ui, palette, |ui| {
            let max_desc = format!(
                "Local display identity exposed to titles (max {} UTF-8 bytes)",
                nyxia_hle::MAX_USER_GAMERTAG_BYTES
            );
            let mut gamertag_lost_focus = false;
            setting_row(ui, palette, "Gamertag", &max_desc, 236.0, |ui| {
                let resp = text_input_with_menu(
                    ui,
                    palette,
                    &mut self.config.user_profile.gamertag,
                    220.0,
                    nyxia_hle::DEFAULT_USER_GAMERTAG,
                    false,
                );
                if resp.lost_focus() {
                    gamertag_lost_focus = true;
                }
            });
            if gamertag_lost_focus && !self.deterministic {
                self.config.user_profile.normalize();
                self.persist_config();
            }

            row_hairline(ui, palette);

            let xuid_str = format!("0x{:016X}", self.config.user_profile.xuid);
            let local_id_str = nyxia_hle::DEFAULT_USER_LOCAL_ID.to_string();
            ui.horizontal(|ui| {
                ui.vertical(|ui| {
                    ui.spacing_mut().item_spacing.y = 2.0;
                    ui.label(
                        theme::text_body("Local identifiers")
                            .strong()
                            .color(palette.text_primary),
                    );
                    ui.label(
                        theme::text_caption("Deterministic offline XUID and local handle")
                            .color(palette.text_muted),
                    );
                });
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;
                    inset_tag(ui, palette, &format!("Local ID: {local_id_str}"));
                    inset_tag(ui, palette, &format!("XUID: {xuid_str}"));
                });
            });
        });

        ui.add_space(18.0);

        section_heading(ui, palette, "Discord status", None);
        grouped_card(ui, palette, |ui| {
            ui.label(
                theme::text_body("Discord Rich Presence")
                    .strong()
                    .color(palette.text_primary),
            );
            ui.label(
                theme::text_caption(
                    "Show launcher and running title status in Discord. Only the title from MicrosoftGame.config is ever sent — never folder names, paths, or profile data. Applies immediately.",
                )
                .color(palette.text_muted),
            );
            ui.add_space(6.0);
            theme::segmented_frame(palette).show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing.x = 2.0;
                    for mode in crate::config::DiscordPresenceMode::ALL {
                        let selected = self.config.discord_presence == mode;
                        if ui
                            .add(
                                theme::animated_segment_button(mode.label(), selected, palette)
                                    .small(),
                            )
                            .clicked()
                            && !selected
                        {
                            self.set_discord_presence_mode(mode);
                        }
                    }
                });
            });
        });

        ui.add_space(18.0);

        section_heading(ui, palette, "Updates", None);
        self.render_version_updates_card(ui, palette);
    }
}

// =============================================================================
// Shared Concept B Settings Layout Primitives
// =============================================================================

fn section_heading(ui: &mut Ui, palette: &ThemePalette, title: &str, right_note: Option<&str>) {
    ui.horizontal(|ui| {
        ui.label(theme::text_body(title).strong().color(palette.text_primary));
        if let Some(note) = right_note {
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(theme::text_mono_caption(note).color(palette.text_muted));
            });
        }
    });
    ui.add_space(6.0);
}

fn grouped_card(ui: &mut Ui, palette: &ThemePalette, add_contents: impl FnOnce(&mut Ui)) {
    theme::card_frame(palette)
        .inner_margin(Margin::symmetric(16, 12))
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            add_contents(ui);
        });
}

fn row_hairline(ui: &mut Ui, palette: &ThemePalette) {
    ui.add_space(8.0);
    let (rect, _) =
        ui.allocate_exact_size(Vec2::new(ui.available_width(), 1.0), egui::Sense::hover());
    let y = rect.center().y;
    ui.painter().line_segment(
        [Pos2::new(rect.left(), y), Pos2::new(rect.right(), y)],
        Stroke::new(1.0, palette.border_hairline),
    );
    ui.add_space(8.0);
}

fn setting_row(
    ui: &mut Ui,
    palette: &ThemePalette,
    title: &str,
    description: &str,
    right_reserve_w: f32,
    right_control: impl FnOnce(&mut Ui),
) {
    let avail_w = ui.available_width();
    ui.horizontal(|ui| {
        ui.vertical(|ui| {
            ui.set_max_width((avail_w - right_reserve_w).max(160.0));
            ui.spacing_mut().item_spacing.y = 2.0;
            ui.label(theme::text_body(title).strong().color(palette.text_primary));
            ui.label(theme::text_caption(description).color(palette.text_muted));
        });
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            right_control(ui);
        });
    });
}

fn tabular_kv_row(
    ui: &mut Ui,
    palette: &ThemePalette,
    label: &str,
    detail: &str,
    right_value: &str,
) {
    let avail_w = ui.available_width();
    ui.horizontal(|ui| {
        ui.vertical(|ui| {
            ui.set_max_width((avail_w - 110.0).max(160.0));
            ui.spacing_mut().item_spacing.y = 2.0;
            ui.label(theme::text_body(label).strong().color(palette.text_primary));
            ui.label(theme::text_mono_caption(detail).color(palette.text_muted));
        });
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label(theme::text_mono_value(right_value).color(palette.text_primary));
        });
    });
}

fn inset_tag(ui: &mut Ui, palette: &ThemePalette, text: &str) {
    egui::Frame::NONE
        .fill(palette.bg_inset)
        .stroke(Stroke::new(1.0, palette.border_hairline))
        .corner_radius(CornerRadius::same(5))
        .inner_margin(Margin::symmetric(6, 2))
        .show(ui, |ui| {
            ui.label(theme::text_mono_caption(text).color(palette.text_secondary));
        });
}

fn subtle_remove_button<'a>(label: &'a str, palette: &'a ThemePalette) -> AnimatedButton<'a> {
    AnimatedButton::new(
        label,
        ButtonVariant::Custom {
            fill: Color32::TRANSPARENT,
            hover_fill: palette.badge_err_bg,
            active_fill: palette.badge_err_bg.lerp_to_gamma(palette.danger, 0.22),
            text: palette.text_muted,
            hover_text: palette.danger,
            border: Color32::TRANSPARENT,
            hover_border: palette.danger.lerp_to_gamma(palette.border_subtle, 0.35),
            base_stroke: 0.0,
        },
        palette,
    )
    .small()
}

// =============================================================================
// Procedural Vector Icons for Settings Rail & Library Rows
// =============================================================================

fn paint_settings_section_icon(
    painter: &Painter,
    rect: Rect,
    section: SettingsSection,
    color: Color32,
) {
    let stroke = Stroke::new(1.2, color);
    let c = rect.center();
    let r = rect.width().min(rect.height()) * 0.45;

    match section {
        SettingsSection::Appearance => {
            // Half-filled contrast circle (matching Concept B Appearance icon).
            painter.circle_stroke(c, r, stroke);
            let mut semi = Vec::with_capacity(11);
            for i in 0..=10 {
                let ang = -PI * 0.5 + PI * (i as f32 / 10.0);
                semi.push(Pos2::new(c.x + r * ang.cos(), c.y + r * ang.sin()));
            }
            painter.add(egui::Shape::convex_polygon(semi, color, Stroke::NONE));
        }
        SettingsSection::Library => {
            paint_folder_icon(painter, rect, color);
        }
        SettingsSection::Saves => {
            // Crisp save disk icon.
            let l = rect.left() + 1.0;
            let ri = rect.right() - 1.0;
            let t = rect.top() + 1.0;
            let b = rect.bottom() - 1.0;
            let cut = 2.8;
            painter.add(egui::Shape::closed_line(
                vec![
                    Pos2::new(l, t),
                    Pos2::new(ri - cut, t),
                    Pos2::new(ri, t + cut),
                    Pos2::new(ri, b),
                    Pos2::new(l, b),
                ],
                stroke,
            ));
            let shutter = Rect::from_min_max(Pos2::new(l + 2.5, t), Pos2::new(ri - 3.5, t + 3.6));
            painter.rect_stroke(
                shutter,
                CornerRadius::ZERO,
                Stroke::new(1.0, color),
                egui::StrokeKind::Inside,
            );
            let label = Rect::from_min_max(Pos2::new(l + 2.2, b - 4.0), Pos2::new(ri - 2.2, b));
            painter.rect_stroke(
                label,
                CornerRadius::ZERO,
                Stroke::new(1.0, color),
                egui::StrokeKind::Inside,
            );
        }
        SettingsSection::Graphics => {
            // Monitor display + stand.
            let screen = Rect::from_min_max(
                Pos2::new(rect.left() + 0.5, rect.top() + 1.0),
                Pos2::new(rect.right() - 0.5, rect.bottom() - 3.2),
            );
            painter.rect_stroke(
                screen,
                CornerRadius::same(2),
                stroke,
                egui::StrokeKind::Inside,
            );
            painter.line_segment(
                [
                    Pos2::new(c.x, screen.bottom()),
                    Pos2::new(c.x, rect.bottom() - 1.0),
                ],
                stroke,
            );
            painter.line_segment(
                [
                    Pos2::new(c.x - 3.0, rect.bottom() - 0.8),
                    Pos2::new(c.x + 3.0, rect.bottom() - 0.8),
                ],
                stroke,
            );
        }
        SettingsSection::Upscaling => {
            // Rising diagonal trend arrow.
            let p0 = Pos2::new(rect.left() + 1.0, rect.bottom() - 2.5);
            let p1 = Pos2::new(c.x - 0.8, c.y + 0.5);
            let p2 = Pos2::new(c.x + 1.2, c.y + 2.0);
            let p3 = Pos2::new(rect.right() - 1.2, rect.top() + 2.2);
            painter.add(egui::Shape::line(vec![p0, p1, p2, p3], stroke));
            painter.line_segment([Pos2::new(p3.x - 3.2, p3.y), p3], stroke);
            painter.line_segment([Pos2::new(p3.x, p3.y + 3.2), p3], stroke);
        }
        SettingsSection::ShaderCache => {
            // Stacked isometric diamond layers.
            let dx = rect.width() * 0.44;
            let dy = 2.4;
            let top_y = rect.top() + 3.4;
            painter.add(egui::Shape::closed_line(
                vec![
                    Pos2::new(c.x, top_y - dy),
                    Pos2::new(c.x + dx, top_y),
                    Pos2::new(c.x, top_y + dy),
                    Pos2::new(c.x - dx, top_y),
                ],
                stroke,
            ));
            for offset in [3.0, 5.8] {
                let y = top_y + offset;
                painter.add(egui::Shape::line(
                    vec![
                        Pos2::new(c.x - dx, y - 0.6),
                        Pos2::new(c.x, y + dy - 0.6),
                        Pos2::new(c.x + dx, y - 0.6),
                    ],
                    Stroke::new(1.1, color),
                ));
            }
        }
        SettingsSection::WindowAudio => {
            // Speaker cone + two subtle wave arcs.
            let l = rect.left() + 1.0;
            painter.add(egui::Shape::closed_line(
                vec![
                    Pos2::new(l, c.y - 2.0),
                    Pos2::new(l + 2.4, c.y - 2.0),
                    Pos2::new(l + 5.2, c.y - 4.4),
                    Pos2::new(l + 5.2, c.y + 4.4),
                    Pos2::new(l + 2.4, c.y + 2.0),
                    Pos2::new(l, c.y + 2.0),
                ],
                stroke,
            ));
            let wave_x = l + 7.6;
            painter.add(egui::Shape::line(
                vec![
                    Pos2::new(wave_x, c.y - 2.2),
                    Pos2::new(wave_x + 1.2, c.y),
                    Pos2::new(wave_x, c.y + 2.2),
                ],
                Stroke::new(1.1, color),
            ));
            painter.add(egui::Shape::line(
                vec![
                    Pos2::new(wave_x + 2.2, c.y - 3.6),
                    Pos2::new(wave_x + 3.6, c.y),
                    Pos2::new(wave_x + 2.2, c.y + 3.6),
                ],
                Stroke::new(1.1, color),
            ));
        }
        SettingsSection::Controls => {
            // Compact gamepad silhouette.
            let body = Rect::from_center_size(c, Vec2::new(rect.width() - 1.0, 7.6));
            painter.rect_stroke(
                body,
                CornerRadius::same(4),
                stroke,
                egui::StrokeKind::Inside,
            );
            // Tiny D-pad cross on left.
            let dl = Pos2::new(body.left() + 3.2, c.y);
            painter.line_segment(
                [Pos2::new(dl.x - 1.4, dl.y), Pos2::new(dl.x + 1.4, dl.y)],
                Stroke::new(1.0, color),
            );
            painter.line_segment(
                [Pos2::new(dl.x, dl.y - 1.4), Pos2::new(dl.x, dl.y + 1.4)],
                Stroke::new(1.0, color),
            );
            // Two face button dots on right.
            painter.circle_filled(Pos2::new(body.right() - 4.0, c.y - 1.1), 0.95, color);
            painter.circle_filled(Pos2::new(body.right() - 2.4, c.y + 1.1), 0.95, color);
        }
        SettingsSection::ProfileUpdates => {
            // User head + shoulders outline.
            painter.circle_stroke(Pos2::new(c.x, rect.top() + 3.8), 2.5, stroke);
            painter.add(egui::Shape::line(
                vec![
                    Pos2::new(rect.left() + 1.5, rect.bottom() - 1.0),
                    Pos2::new(rect.left() + 3.0, rect.bottom() - 3.8),
                    Pos2::new(c.x, rect.bottom() - 4.5),
                    Pos2::new(rect.right() - 3.0, rect.bottom() - 3.8),
                    Pos2::new(rect.right() - 1.5, rect.bottom() - 1.0),
                ],
                stroke,
            ));
        }
    }
}

fn paint_folder_icon(painter: &Painter, rect: Rect, color: Color32) {
    let stroke = Stroke::new(1.2, color);
    let l = rect.left() + 0.8;
    let r = rect.right() - 0.8;
    let t = rect.top() + 1.6;
    let b = rect.bottom() - 1.2;
    let tab_x = l + rect.width() * 0.38;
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

fn paint_archive_icon(painter: &Painter, rect: Rect, color: Color32) {
    let stroke = Stroke::new(1.2, color);
    let c = rect.center();
    let rad = rect.width().min(rect.height()) * 0.45;
    let dx = rad * 0.866_025_4;
    let dy = rad * 0.5;
    let top = Pos2::new(c.x, c.y - rad);
    let tr = Pos2::new(c.x + dx, c.y - dy);
    let br = Pos2::new(c.x + dx, c.y + dy);
    let bot = Pos2::new(c.x, c.y + rad);
    let bl = Pos2::new(c.x - dx, c.y + dy);
    let tl = Pos2::new(c.x - dx, c.y - dy);
    painter.add(egui::Shape::closed_line(
        vec![top, tr, br, bot, bl, tl],
        stroke,
    ));
    let inner = Stroke::new(1.05, color);
    painter.line_segment([tl, c], inner);
    painter.line_segment([tr, c], inner);
    painter.line_segment([c, bot], inner);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::headless_png::{
        SHOWCASE_HEIGHT, SHOWCASE_WIDTH, encode_rgba_png, render_egui_closure_rgba,
    };
    use crate::ui::Tab;

    #[test]
    fn all_settings_sections_render_deterministically() {
        for section in SettingsSection::ALL {
            let mut app = NyxiaApp::new_showcase(Tab::Settings, ThemeId::EmeraldDark);
            app.settings_section = section;
            let bg = app.palette().bg_canvas.to_array();
            let a = render_egui_closure_rgba(SHOWCASE_WIDTH, SHOWCASE_HEIGHT, bg, 0.0, |c| {
                app.render_ui(c);
            });
            let mut app_b = NyxiaApp::new_showcase(Tab::Settings, ThemeId::EmeraldDark);
            app_b.settings_section = section;
            let b = render_egui_closure_rgba(SHOWCASE_WIDTH, SHOWCASE_HEIGHT, bg, 0.0, |c| {
                app_b.render_ui(c);
            });
            assert_eq!(
                a, b,
                "Settings section {section:?} must render deterministically"
            );
        }
    }

    #[test]
    fn leaving_controls_section_clears_key_capture() {
        let mut app = NyxiaApp::new_showcase(Tab::Settings, ThemeId::EmeraldDark);
        app.settings_section = SettingsSection::Controls;
        app.capturing_control = Some(ControlSlot::A);

        let ctx = egui::Context::default();
        let raw = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(
                Pos2::ZERO,
                Vec2::new(SHOWCASE_WIDTH as f32, SHOWCASE_HEIGHT as f32),
            )),
            time: Some(0.0),
            focused: true,
            ..Default::default()
        };
        let mut out = ctx.run_pass(raw.clone(), |c| app.render_ui(c));
        out.textures_delta.clear();
        assert_eq!(app.capturing_control, Some(ControlSlot::A));

        app.settings_section = SettingsSection::Appearance;
        let mut out2 = ctx.run_pass(raw, |c| app.render_ui(c));
        out2.textures_delta.clear();
        assert_eq!(app.capturing_control, None);
    }

    #[test]
    #[ignore = "Manual visual preview dump for Slice 4 Settings sections"]
    fn dump_slice4_settings_previews() {
        let out_dir = std::env::var_os("NYXIA_PREVIEW_OUT_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("target/slice4-previews"));
        std::fs::create_dir_all(&out_dir).expect("create preview output dir");

        let cases = [
            (
                "after_settings_light.png",
                SettingsSection::Appearance,
                ThemeId::EmeraldLight,
            ),
            (
                "after_settings_saves.png",
                SettingsSection::Saves,
                ThemeId::EmeraldDark,
            ),
            (
                "after_settings_graphics.png",
                SettingsSection::Graphics,
                ThemeId::EmeraldDark,
            ),
            (
                "after_settings_controls.png",
                SettingsSection::Controls,
                ThemeId::EmeraldDark,
            ),
        ];

        for (filename, section, theme_id) in cases {
            let mut app = NyxiaApp::new_showcase(Tab::Settings, theme_id);
            app.settings_section = section;
            let bg = app.palette().bg_canvas.to_array();
            let rgba = render_egui_closure_rgba(SHOWCASE_WIDTH, SHOWCASE_HEIGHT, bg, 0.0, |c| {
                app.render_ui(c);
            });
            let png = encode_rgba_png(SHOWCASE_WIDTH, SHOWCASE_HEIGHT, &rgba)
                .expect("encode preview png");
            let dest = out_dir.join(filename);
            std::fs::write(&dest, png).expect("write preview png");
            println!("wrote {}", dest.display());
        }
    }
}
