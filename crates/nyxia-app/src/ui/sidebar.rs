use egui::{CornerRadius, Margin, RichText, Stroke, Ui, Vec2};

use super::{NyxiaApp, Tab};
use crate::theme::{self, ThemePalette};
use crate::version;

impl NyxiaApp {
    pub(super) fn render_sidebar(&mut self, ui: &mut Ui, palette: &ThemePalette) {
        egui::Panel::left("nyxia_sidebar")
            .resizable(false)
            .exact_size(214.0)
            .show_separator_line(false)
            .frame(
                egui::Frame::NONE
                    .fill(palette.bg_sidebar)
                    .stroke(Stroke::new(1.0, palette.border_subtle))
                    .inner_margin(Margin::symmetric(14, 18)),
            )
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    theme::paint_nx_badge(ui, 40.0, palette);
                    ui.add_space(4.0);
                    ui.vertical(|ui| {
                        ui.spacing_mut().item_spacing.y = 1.0;
                        ui.label(
                            RichText::new("NYXIA")
                                .size(20.0)
                                .strong()
                                .color(palette.text_primary),
                        );
                        ui.label(
                            RichText::new("XBOX SERIES X|S")
                                .size(9.5)
                                .strong()
                                .color(palette.accent_bright),
                        );
                    });
                });

                ui.add_space(12.0);
                let (line_rect, _) = ui.allocate_exact_size(
                    Vec2::new(ui.available_width(), 2.0),
                    egui::Sense::hover(),
                );
                ui.painter().rect_filled(line_rect, 1.0, palette.border);
                ui.add_space(12.0);

                ui.label(
                    RichText::new("NAVIGATION")
                        .size(10.0)
                        .strong()
                        .color(palette.text_muted),
                );
                ui.add_space(4.0);

                self.nav_button(
                    ui,
                    palette,
                    Tab::Library,
                    "Game Library",
                    "Browse .szvd & folders",
                );
                ui.add_space(4.0);
                self.nav_button(
                    ui,
                    palette,
                    Tab::Packer,
                    ".szvd Packer",
                    "Compress, delta & verify",
                );
                ui.add_space(4.0);
                self.nav_button(
                    ui,
                    palette,
                    Tab::Settings,
                    "Settings",
                    "Themes, config & GPU",
                );

                ui.with_layout(egui::Layout::bottom_up(egui::Align::Min), |ui| {
                    ui.add_space(2.0);
                    ui.label(
                        RichText::new("Gantry VkHost · Vulkan 1.3")
                            .size(10.5)
                            .color(palette.text_muted),
                    );
                    ui.label(
                        RichText::new(self.config_status.summary_label())
                            .size(10.5)
                            .color(palette.text_secondary),
                    );
                    ui.add_space(6.0);

                    let toggle_label = if self.config.theme.is_dark() {
                        "Switch to Light Theme"
                    } else {
                        "Switch to Dark Theme"
                    };
                    if ui
                        .add(
                            theme::animated_button(toggle_label, palette)
                                .min_size(Vec2::new(ui.available_width(), 26.0)),
                        )
                        .clicked()
                    {
                        let next = self.config.theme.toggled_dark_light();
                        self.set_theme(ui.ctx(), next);
                    }

                    ui.add_space(6.0);
                    ui.horizontal(|ui| {
                        theme::pill_badge(
                            ui,
                            "PORTABLE",
                            palette.accent_soft_bg,
                            palette.accent_soft,
                            palette.border,
                        );
                        let sha_hint = if self.deterministic {
                            "showcase"
                        } else {
                            version::GIT_SHA
                        };
                        let target_hint = if self.deterministic {
                            "portable"
                        } else {
                            std::env::consts::OS
                        };
                        ui.scope(|ui| {
                            theme::pill_badge(
                                ui,
                                version::display_version(),
                                palette.badge_warn_bg,
                                palette.badge_warn_fg,
                                palette.badge_warn_border,
                            );
                        })
                        .response
                        .on_hover_text(format!(
                            "Installed: {} ({sha_hint}) · {target_hint}/{}",
                            version::display_version(),
                            std::env::consts::ARCH
                        ));
                    });
                });
            });
    }

    fn nav_button(
        &mut self,
        ui: &mut Ui,
        palette: &ThemePalette,
        tab: Tab,
        title: &str,
        subtitle: &str,
    ) {
        let selected = self.active_tab == tab;
        let bg_idx = ui.painter().add(egui::Shape::Noop);
        let inner_resp = egui::Frame::NONE
            .corner_radius(CornerRadius::same(8))
            .inner_margin(Margin::symmetric(11, 9))
            .show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                ui.vertical(|ui| {
                    ui.spacing_mut().item_spacing.y = 2.0;
                    ui.label(RichText::new(title).size(13.5).strong().color(if selected {
                        palette.accent_soft
                    } else {
                        palette.text_primary
                    }));
                    ui.label(RichText::new(subtitle).size(10.5).color(palette.text_muted));
                });
            })
            .response;

        let rect = inner_resp.rect;
        let mut resp = inner_resp.interact(egui::Sense::click());
        let hovered = resp.hovered();
        let pressed = resp.is_pointer_button_down_on();
        let t = if self.deterministic {
            0.0
        } else {
            ui.ctx().animate_bool_with_time(resp.id, hovered, 0.14)
        };

        let (rest_fill, hover_fill, rest_border, hover_border, base_stroke) = if selected {
            (
                palette.accent_soft_bg,
                palette.accent_soft_bg.lerp_to_gamma(palette.accent, 0.18),
                palette.accent,
                palette.accent_bright,
                1.2,
            )
        } else {
            (
                palette.bg_card,
                palette.bg_hover,
                palette.border_subtle,
                palette.accent_bright,
                1.0,
            )
        };
        let fill = if pressed {
            palette.accent_soft_bg
        } else {
            rest_fill.lerp_to_gamma(hover_fill, t)
        };
        let border_col = rest_border.lerp_to_gamma(hover_border, t);
        let stroke_w = base_stroke + 0.5 * t;
        ui.painter().set(
            bg_idx,
            egui::epaint::RectShape::new(
                rect,
                CornerRadius::same(8),
                fill,
                Stroke::new(stroke_w, border_col),
                egui::StrokeKind::Inside,
            ),
        );

        if hovered {
            resp = resp.on_hover_cursor(egui::CursorIcon::PointingHand);
        }
        if resp.clicked() {
            self.active_tab = tab;
        }
    }
}
