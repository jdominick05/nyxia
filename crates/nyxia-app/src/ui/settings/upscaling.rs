//! The upscaling section of the settings page.

use egui::Ui;

use super::{grouped_card, row_hairline, section_heading, setting_row};
use crate::theme::{self, ThemePalette};
use crate::ui::NyxiaApp;
use crate::upscale::{FrameCapMode, Fsr4Tier, UpscalerBackend, UpscalerQuality};

impl NyxiaApp {
    pub(super) fn render_upscaling_section(&mut self, ui: &mut Ui, palette: &ThemePalette) {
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
            ui.add_space(6.0);
            ui.label(
                theme::text_caption(
                    "Running titles do not use the upscaler yet. These settings apply to the 3D \
                     demo and the Capability Bench, which use Nyxia's own filter.",
                )
                .color(palette.text_muted),
            );
            if !self.deterministic
                && let Some(reason) = self.ffx_probe.refusal_reason()
            {
                ui.add_space(4.0);
                ui.label(
                    theme::text_caption(format!(
                        "Refused fidelityfx/ library ({reason}); falling back to Nyxia's own filter."
                    ))
                    .color(palette.danger),
                );
            }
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
                theme::text_caption("Upscaler for the 3D demo and the Capability Bench")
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
                theme::text_caption("Internal render resolution ratio before the upscale")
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
                "Sharpening strength after the upscale",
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
                "Frame generation",
                "Used by the Capability Bench only, with Nyxia's own filter",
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
}
