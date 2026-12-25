use std::path::PathBuf;

use egui::{CornerRadius, Margin, ProgressBar, ScrollArea, Stroke, Ui};

use super::NyxiaApp;
use super::widgets::{accent_button, text_input_with_menu, theme_swatch_button};
use crate::artwork;
use crate::config::{
    ConfigStorageStatus, MouseReleaseShortcut, NyxiaConfig, UserProfileConfig, default_thread_count,
};
use crate::input_mapping::{
    BindableKey, ControlSlot, InputMapping, InputPreset, contextual_hotkey_note,
    reserved_hotkey_reason,
};
use crate::library::{self, format_count};
use crate::perf_hud::PerfOverlayLevel;
use crate::theme::{self, ThemeId, ThemePalette};
use crate::upscale::{FrameCapMode, Fsr4Tier, UpscalerBackend, UpscalerQuality};

impl NyxiaApp {
    pub(super) fn render_settings_tab(&mut self, ui: &mut Ui, palette: &ThemePalette) {
        ui.vertical(|ui| {
            ui.spacing_mut().item_spacing.y = 2.0;
            ui.label(theme::text_page_title("System & settings").color(palette.text_primary));
            ui.label(
                theme::text_caption(
                    "Appearance themes, cover art, portable configuration, and Gantry Vulkan 1.3 GPU settings",
                )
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
                        theme::text_section_title("Appearance & color theme")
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
                        theme::text_body("Cover art:")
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
                        theme::text_caption("SteamGridDB API key:").color(palette.text_secondary),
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
                        .add(theme::animated_button("Clear cache", palette))
                        .clicked()
                        && !self.deterministic
                    {
                        match artwork::clear_art_cache(&self.art_cache_dir) {
                            Ok(n) => {
                                self.art_textures.clear();
                                self.art_feedback = Some(format!(
                                    "Cleared {}.",
                                    format_count(n as u64, "cached cover", "cached covers")
                                ));
                            }
                            Err(err) => {
                                self.art_feedback =
                                    Some(format!("Failed to clear cover art cache: {err}"));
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
                        theme::text_section_title("Portable configuration")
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
                        if ui.add(accent_button("Save config", palette)).clicked() {
                            self.config.default_chunk_kib = self.packer_chunk_kib;
                            self.config.default_zstd_level = self.packer_zstd_level;
                            self.config.default_threads = self.packer_threads;
                            self.config.align_4k = self.packer_align_4k;
                            self.persist_config();
                        }
                        if ui
                            .add(theme::animated_button("Reset defaults", palette))
                            .clicked()
                        {
                            self.config = NyxiaConfig::default();
                            self.capturing_control = None;
                            self.controls_feedback = None;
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
                        theme::text_caption(format!(
                            "Config file: {} (schema v{})",
                            self.config_status.path().display(),
                            self.config.version
                        ))
                        .color(palette.text_secondary),
                    );
                    if let Some(feedback) = &self.config_feedback {
                        ui.label(theme::text_caption("·").color(palette.text_muted));
                        let (msg, color) = match feedback {
                            Ok(s) => (s.as_str(), palette.accent_bright),
                            Err(e) => (e.as_str(), palette.badge_warn_fg),
                        };
                        ui.label(theme::text_caption(msg).color(color));
                    }
                });

                ui.add_space(4.0);
                ui.label(
                    theme::text_body("Library folders & standalone .szvd archives")
                        .strong()
                        .color(palette.text_primary),
                );

                let mut remove_dir_idx: Option<usize> = None;
                for (i, dir) in self.config.library_dirs.iter().enumerate() {
                    ui.horizontal(|ui| {
                        ui.label(
                            theme::text_caption(format!("[DIR] {}", dir.display()))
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
                            theme::text_caption(format!("[.SZVD] {}", file.display()))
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
                            if changed {
                                self.persist_config();
                                self.rescan_library();
                            }
                            self.new_dir_input.clear();
                        }
                    }
                    if ui
                        .add(theme::animated_button("Browse folder...", palette))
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
                        theme::text_section_title("Gantry Vulkan 1.3 GPU & validation self-test")
                            .color(palette.text_primary),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .add_enabled(
                                !self.smoke_running,
                                accent_button(
                                    if self.smoke_running {
                                        "Running smoke test..."
                                    } else {
                                        "Run Vulkan validation smoke test"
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
                        ui.label(theme::text_caption(status_txt).color(palette.text_secondary));
                    });
                }

                ui.add_space(6.0);

                if self.devices.is_empty() {
                    ui.label(
                        theme::text_caption(if self.devices_probing {
                            "Probing Vulkan 1.3 physical devices via Gantry VkHost..."
                        } else {
                            "No Vulkan 1.3 adapters detected on this host."
                        })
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
                                    theme::text_body(&dev.name)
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
                                    theme::text_caption(format!(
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
                                            theme::text_caption(format!(
                                                "{} · {} · {} · {} · {:.2} ms",
                                                report.adapter_name,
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
                                        theme::text_caption(format!(
                                            "Vulkan smoke test failed: {err}"
                                        ))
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
                    .unwrap_or("Vulkan 1.3 adapter");
                let (_, fsr4_badge) = if self.deterministic {
                    Fsr4Tier::classify(active_adapter)
                } else if let Some(dev) = selected_dev {
                    Fsr4Tier::classify_with_pci(&dev.name, dev.vendor_id, dev.device_id)
                } else {
                    Fsr4Tier::classify(active_adapter)
                };

                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        theme::text_section_title("Upscaling & frame generation (FidelityFX)")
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
                        theme::text_body("Backend:")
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
                        theme::text_body("Quality:")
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
                    ui.label(theme::text_caption("Sharpness:").color(palette.text_secondary));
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
                            "FSR 3.1.5 optical flow frame generation",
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
                        theme::text_body("Frame pacing:")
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

            ui.add_space(5.0);
            self.render_game_window_settings_card(ui, palette);

            ui.add_space(5.0);
            self.render_user_profile_card(ui, palette);

            ui.add_space(5.0);
            self.render_controls_card(ui, palette);
        });
    }

    fn render_controls_card(&mut self, ui: &mut Ui, palette: &ThemePalette) {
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

        theme::card_frame(palette)
            .inner_margin(Margin::symmetric(13, 8))
            .show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        theme::text_section_title("Controller bindings")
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
                            .add(theme::animated_button("Reset to defaults", palette))
                            .clicked()
                        {
                            self.config.game_window.input_mapping = InputMapping::default();
                            self.capturing_control = None;
                            self.controls_feedback = None;
                            persist = true;
                        }
                    });
                });

                ui.add_space(4.0);
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        theme::text_body("Preset:")
                            .strong()
                            .color(palette.text_secondary),
                    );
                    for preset in InputPreset::SELECTABLE {
                        let selected = self.config.game_window.input_mapping.preset == preset;
                        let btn =
                            theme::animated_pill_button(preset.label(), selected, palette).small();
                        if ui.add(btn).clicked() {
                            self.config.game_window.input_mapping.apply_preset(preset);
                            self.capturing_control = None;
                            self.controls_feedback = None;
                            persist = true;
                        }
                    }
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
                    ui.add_space(3.0);
                    let (msg, color) = match feedback {
                        Ok(s) => (s.as_str(), palette.accent_bright),
                        Err(e) => (e.as_str(), palette.badge_warn_fg),
                    };
                    ui.label(theme::text_caption(msg).color(color));
                }

                ui.add_space(6.0);
                const GROUPS: &[(&str, &[ControlSlot])] = &[
                    (
                        "Face & menu",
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
                        "Shoulders, triggers & stick clicks",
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
                        "Left stick",
                        &[
                            ControlSlot::LeftStickUp,
                            ControlSlot::LeftStickDown,
                            ControlSlot::LeftStickLeft,
                            ControlSlot::LeftStickRight,
                        ],
                    ),
                    (
                        "Right stick",
                        &[
                            ControlSlot::RightStickUp,
                            ControlSlot::RightStickDown,
                            ControlSlot::RightStickLeft,
                            ControlSlot::RightStickRight,
                        ],
                    ),
                ];

                for (group_idx, (group_title, slots)) in GROUPS.iter().enumerate() {
                    ui.label(
                        theme::text_caption(*group_title)
                            .strong()
                            .color(palette.text_secondary),
                    );
                    egui::Grid::new(("nyxia_settings_controls_grid", group_idx))
                        .num_columns(4)
                        .spacing([14.0, 4.0])
                        .striped(true)
                        .show(ui, |ui| {
                            for &slot in *slots {
                                let bound = self.config.game_window.input_mapping.get_slot(slot);
                                let capturing = self.capturing_control == Some(slot);
                                ui.label(
                                    theme::text_body(slot.label()).color(palette.text_primary),
                                );
                                let btn_label = if capturing {
                                    "Press key...".to_string()
                                } else {
                                    bound.map_or("Unbound", BindableKey::label).to_string()
                                };
                                let btn = if capturing {
                                    accent_button(&btn_label, palette).small()
                                } else {
                                    theme::animated_button(&btn_label, palette).small()
                                };
                                if ui.add(btn).clicked() && !captured_this_frame {
                                    self.capturing_control =
                                        if capturing { None } else { Some(slot) };
                                    self.controls_feedback = None;
                                }
                                if capturing {
                                    if ui
                                        .add(theme::animated_button("Cancel", palette).small())
                                        .clicked()
                                    {
                                        self.capturing_control = None;
                                    }
                                    ui.label(
                                        theme::text_caption("Waiting for key")
                                            .color(palette.accent_soft),
                                    );
                                } else if let Some(bk) = bound {
                                    if ui
                                        .add(theme::animated_button("Clear", palette).small())
                                        .clicked()
                                    {
                                        self.config.game_window.input_mapping.clear_slot(slot);
                                        self.controls_feedback = None;
                                        persist = true;
                                    }
                                    if let Some(reason) =
                                        reserved_hotkey_reason(bk, release_shortcut)
                                    {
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
                                        ui.label(
                                            theme::text_caption(note).color(palette.text_muted),
                                        );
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
                    ui.add_space(4.0);
                }

                ui.label(
                    theme::text_caption(format!(
                        "Reserved hotkeys: F3 (Performance HUD) · F11 (Fullscreen) · F12 (Screenshot) · {} (Mouse release). Shift+Tab, Alt+Enter, and Esc (when the overlay is open) stay guarded automatically. Mouse look is planned for a follow-up update.",
                        release_shortcut.label()
                    ))
                    .color(palette.text_muted),
                );
            });

        if persist && !self.deterministic {
            self.persist_config();
        }
    }

    fn render_user_profile_card(&mut self, ui: &mut Ui, palette: &ThemePalette) {
        theme::card_frame(palette)
            .inner_margin(Margin::symmetric(13, 8))
            .show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                ui.horizontal(|ui| {
                    ui.label(theme::text_section_title("User profile").color(palette.text_primary));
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
                ui.add_space(4.0);
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        theme::text_body("Gamertag:")
                            .strong()
                            .color(palette.text_secondary),
                    );
                    let resp = text_input_with_menu(
                        ui,
                        palette,
                        &mut self.config.user_profile.gamertag,
                        220.0,
                        nyxia_hle::DEFAULT_USER_GAMERTAG,
                        false,
                    );
                    if resp.lost_focus() && !self.deterministic {
                        self.config.user_profile.normalize();
                        self.persist_config();
                    }
                    ui.label(
                        theme::text_caption(format!(
                            "(max {} UTF-8 bytes)",
                            nyxia_hle::MAX_USER_GAMERTAG_BYTES
                        ))
                        .color(palette.text_muted),
                    );
                });
                ui.add_space(2.0);
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    ui.label(theme::text_caption("XUID:").color(palette.text_muted));
                    ui.label(
                        theme::text_mono_value(format!("0x{:016X}", self.config.user_profile.xuid))
                            .color(palette.text_secondary),
                    );
                    ui.label(theme::text_caption("· Local ID:").color(palette.text_muted));
                    ui.label(
                        theme::text_mono_value(nyxia_hle::DEFAULT_USER_LOCAL_ID.to_string())
                            .color(palette.text_secondary),
                    );
                });
            });
    }

    fn render_game_window_settings_card(&mut self, ui: &mut Ui, palette: &ThemePalette) {
        theme::card_frame(palette)
            .inner_margin(Margin::symmetric(13, 8))
            .show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                ui.label(
                    theme::text_section_title("Game window & overlay").color(palette.text_primary),
                );
                ui.add_space(4.0);
                let mut changed = false;
                ui.horizontal_wrapped(|ui| {
                    if ui
                        .checkbox(
                            &mut self.config.game_window.borderless_fullscreen,
                            "Borderless fullscreen (Alt+Enter / F11)",
                        )
                        .changed()
                    {
                        for win in &mut self.title_windows {
                            win.game_window.fullscreen =
                                self.config.game_window.borderless_fullscreen;
                        }
                        changed = true;
                    }
                    if ui
                        .checkbox(
                            &mut self.config.game_window.preserve_aspect_ratio,
                            "Preserve aspect ratio (letterboxing)",
                        )
                        .changed()
                    {
                        changed = true;
                    }
                    if ui
                        .checkbox(
                            &mut self.config.game_window.show_compilation_indicator,
                            "Show shader compilation indicator",
                        )
                        .on_hover_text(
                            "Shows an in-game indicator while new shaders compile. The startup progress screen is always shown.",
                        )
                        .changed()
                    {
                        changed = true;
                    }
                    if ui
                        .checkbox(&mut self.config.game_window.always_on_top, "Always on top")
                        .changed()
                    {
                        for win in &mut self.title_windows {
                            win.game_window.always_on_top = self.config.game_window.always_on_top;
                        }
                        changed = true;
                    }
                });
                ui.add_space(4.0);
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        theme::text_caption("Performance HUD (F3):").color(palette.text_secondary),
                    );
                    for level in PerfOverlayLevel::ALL {
                        let selected = self.config.game_window.perf_overlay == level;
                        let btn =
                            theme::animated_pill_button(level.label(), selected, palette).small();
                        if ui.add(btn).clicked() && !selected {
                            self.config.game_window.perf_overlay = level;
                            changed = true;
                        }
                    }
                });
                ui.add_space(4.0);
                ui.horizontal_wrapped(|ui| {
                    if ui
                        .checkbox(&mut self.config.game_window.audio_muted, "Mute audio")
                        .changed()
                    {
                        for win in &self.title_windows {
                            win.session
                                .set_audio_muted(self.config.game_window.audio_muted);
                        }
                        changed = true;
                    }
                    let mut vol_pct = (self.config.game_window.audio_volume * 100.0)
                        .round()
                        .clamp(0.0, 100.0);
                    if ui
                        .add(
                            egui::Slider::new(&mut vol_pct, 0.0..=100.0)
                                .suffix("%")
                                .text("Master volume"),
                        )
                        .changed()
                    {
                        let vol = (vol_pct / 100.0).clamp(0.0, 1.0);
                        self.config.game_window.audio_volume = vol;
                        for win in &self.title_windows {
                            win.session.set_audio_volume(vol);
                        }
                        changed = true;
                    }
                });
                ui.add_space(4.0);
                ui.horizontal_wrapped(|ui| {
                    if ui
                        .checkbox(
                            &mut self.config.game_window.mouse_capture,
                            "Mouse capture on click",
                        )
                        .changed()
                    {
                        changed = true;
                    }
                    ui.label(theme::text_caption("Release:").color(palette.text_secondary));
                    for sc in MouseReleaseShortcut::ALL {
                        let selected = self.config.game_window.mouse_release_shortcut == sc;
                        let btn =
                            theme::animated_pill_button(sc.label(), selected, palette).small();
                        if ui.add(btn).clicked() && !selected {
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
                    }
                });
                if changed && !self.deterministic {
                    self.persist_config();
                }
            });
    }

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

    fn render_shader_cache_card(&mut self, ui: &mut Ui, palette: &ThemePalette) {
        let session_active = !self.title_windows.is_empty();
        theme::card_frame(palette)
            .inner_margin(Margin::symmetric(13, 8))
            .show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                ui.horizontal(|ui| {
                    ui.label(
                        theme::text_section_title("Shader & pipeline cache")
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
                            theme::animated_button("Clear shader & pipeline cache", palette),
                        );
                        let clear_btn = if session_active {
                            clear_btn.on_disabled_hover_text(
                                "Stop active game sessions before clearing the shader and pipeline caches.",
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
                                        "Cleared shader and pipeline caches ({}, {}).",
                                        format_count(files as u64, "file", "files"),
                                        crate::pipeline_cache::format_bytes_human(bytes)
                                    ));
                                }
                                Err(err) => {
                                    self.shader_cache_feedback =
                                        Some(format!("Failed to clear caches: {err}"));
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
                        theme::text_body("Persist SPIR-V shader cache & Vulkan pipeline cache")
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
                        theme::text_caption(format!(
                            "Vulkan pipeline cache: {} ({})",
                            pc_path.display(),
                            crate::pipeline_cache::format_bytes_human(snap.pipeline_bytes)
                        ))
                        .color(palette.text_muted),
                    );
                } else {
                    ui.label(
                        theme::text_caption("Vulkan pipeline cache: inactive")
                            .color(palette.text_muted),
                    );
                }
                if let Some(sc_path) = &snap.shader_path {
                    let entries_note = match (snap.shader_entries, snap.shader_matches_build) {
                        (Some(count), Some(true)) => {
                            format!(", {}", format_count(count as u64, "entry", "entries"))
                        }
                        (Some(count), Some(false)) => {
                            format!(
                                ", {} (stale build fingerprint)",
                                format_count(count as u64, "entry", "entries")
                            )
                        }
                        _ => String::new(),
                    };
                    ui.label(
                        theme::text_caption(format!(
                            "SPIR-V shader cache: {} ({}{entries_note})",
                            sc_path.display(),
                            crate::pipeline_cache::format_bytes_human(snap.shader_bytes)
                        ))
                        .color(palette.text_muted),
                    );
                } else {
                    ui.label(
                        theme::text_caption("SPIR-V shader cache: inactive")
                            .color(palette.text_muted),
                    );
                }

                if let Some(msg) = &self.shader_cache_feedback {
                    ui.add_space(2.0);
                    ui.label(theme::text_caption(msg).color(palette.accent_soft));
                }
            });
    }
}
