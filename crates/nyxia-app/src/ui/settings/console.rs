//! Console model selection card on the Graphics & GPU settings page.

use egui::Ui;

use super::{grouped_card, section_heading};
use crate::config::ConsoleModelSetting;
use crate::theme::{self, ThemePalette};
use crate::ui::NyxiaApp;

impl NyxiaApp {
    pub(super) fn render_console_model_card(&mut self, ui: &mut Ui, palette: &ThemePalette) {
        ui.add_space(18.0);
        section_heading(ui, palette, "Console", None);
        grouped_card(ui, palette, |ui| {
            ui.label(
                theme::text_body("Console model")
                    .strong()
                    .color(palette.text_primary),
            );
            ui.label(
                theme::text_caption(
                    "Model reported to titles when they start next. Overridden by NYXIA_CONSOLE_MODEL for test runs.",
                )
                .color(palette.text_muted),
            );
            ui.add_space(6.0);
            theme::segmented_frame(palette).show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing.x = 2.0;
                    for model in ConsoleModelSetting::ALL {
                        let selected = self.config.console_model == model;
                        if ui
                            .add(
                                theme::animated_segment_button(model.label(), selected, palette)
                                    .small(),
                            )
                            .clicked()
                            && !selected
                        {
                            self.config.console_model = model;
                            if !self.deterministic {
                                self.persist_config();
                            }
                        }
                    }
                });
            });

            if !self.deterministic
                && let Some(overridden) = nyxia_hle::console_model::env_override()
            {
                ui.add_space(6.0);
                ui.label(
                    theme::text_caption(format!(
                        "NYXIA_CONSOLE_MODEL overrides this setting to {} for this process.",
                        overridden.label()
                    ))
                    .color(palette.badge_info_fg),
                );
            }
        });
    }
}
