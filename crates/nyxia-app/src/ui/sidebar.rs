use std::f32::consts::TAU;

use egui::{Color32, CornerRadius, Margin, Painter, Pos2, Rect, Stroke, Ui, Vec2};

use super::{NyxiaApp, Tab};
use crate::config::ConfigStorageStatus;
use crate::theme::{self, ThemePalette};
use crate::version;

#[derive(Debug, Clone, Copy)]
enum NavIcon {
    Library,
    Packer,
    Settings,
}

#[derive(Debug, Clone, Copy)]
enum ThemeIcon {
    Moon,
    Sun,
}

impl NyxiaApp {
    pub(super) fn render_sidebar(&mut self, ui: &mut Ui, palette: &ThemePalette) {
        egui::Panel::left("nyxia_sidebar")
            .resizable(false)
            .exact_size(192.0)
            .show_separator_line(false)
            .frame(
                egui::Frame::NONE
                    .fill(palette.bg_sidebar)
                    .inner_margin(Margin {
                        left: 12,
                        right: 12,
                        top: 0,
                        bottom: 14,
                    }),
            )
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

                // Minimal centered NX hexagonal brand header (~56px to hairline divider).
                let mut header_bottom_y = panel_clip.top() + 56.0;
                let mut badge_rect = Rect::NOTHING;
                ui.scope(|ui| {
                    ui.spacing_mut().item_spacing.y = 0.0;
                    ui.add_space(9.0);
                    badge_rect = ui
                        .horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 0.0;
                            let pad = ((ui.available_width() - 38.0) * 0.5).max(0.0);
                            ui.add_space(pad);
                            theme::paint_nx_badge(ui, 38.0, palette)
                        })
                        .inner;
                    ui.add_space(9.0);
                    header_bottom_y = ui.cursor().top();
                    paint_full_width_hairline(ui, panel_clip, palette.border_hairline);
                });

                if !self.deterministic {
                    let header_band = Rect::from_min_max(
                        panel_clip.min,
                        Pos2::new(panel_clip.right(), header_bottom_y),
                    );
                    let drag_resp = super::chrome::attach_window_drag_area(
                        ui,
                        header_band,
                        ui.make_persistent_id("nyxia_sidebar_brand_drag"),
                    );
                    if ui.rect_contains_pointer(badge_rect) {
                        drag_resp.on_hover_text(version::window_title());
                    }
                }

                ui.add_space(6.0);

                // Single-line navigation items (no "NAVIGATION" header or 2-line cards).
                let count = self.library_entries.len();
                self.nav_item(
                    ui,
                    palette,
                    Tab::Library,
                    "Library",
                    NavIcon::Library,
                    (count > 0).then_some(count),
                );
                ui.add_space(4.0);
                self.nav_item(
                    ui,
                    palette,
                    Tab::Packer,
                    "Archive Packer",
                    NavIcon::Packer,
                    None,
                );
                ui.add_space(4.0);
                self.nav_item(
                    ui,
                    palette,
                    Tab::Settings,
                    "Settings",
                    NavIcon::Settings,
                    None,
                );

                // Pinned footer: hairline divider + Dark|Light segmented toggle + quiet metadata row.
                ui.with_layout(egui::Layout::bottom_up(egui::Align::Min), |ui| {
                    // Bottom metadata row: version on left, status dot + Portable on right.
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
                    let is_fallback = matches!(
                        self.config_status,
                        ConfigStorageStatus::InMemoryFallback { .. }
                    );
                    let status_label = if is_fallback { "In-memory" } else { "Portable" };
                    let status_dot_col = if is_fallback {
                        palette.badge_warn_fg
                    } else {
                        palette.accent
                    };
                    let config_tooltip = format!(
                        "{} — {}",
                        self.config_status.summary_label(),
                        self.config_status.path().display()
                    );

                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 5.0;
                        ui.label(
                            theme::text_mono_caption(version::display_version())
                                .color(palette.text_muted),
                        )
                        .on_hover_text(format!(
                            "Installed: {} ({sha_hint}) · {target_hint}/{}",
                            version::display_version(),
                            std::env::consts::ARCH
                        ));

                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.spacing_mut().item_spacing.x = 5.0;
                            ui.label(theme::text_badge(status_label).color(palette.text_secondary))
                                .on_hover_text(&config_tooltip);
                            let (dot_rect, dot_resp) =
                                ui.allocate_exact_size(Vec2::splat(6.0), egui::Sense::hover());
                            ui.painter()
                                .circle_filled(dot_rect.center(), 3.0, status_dot_col);
                            dot_resp.on_hover_text(config_tooltip);
                        });
                    });

                    ui.add_space(9.0);

                    // Compact Dark | Light segmented control.
                    let is_dark = self.config.theme.is_dark();
                    let mut requested_dark: Option<bool> = None;
                    theme::segmented_frame(palette).show(ui, |ui| {
                        ui.set_min_width(ui.available_width());
                        let total_w = ui.available_width();
                        let half_w = ((total_w - 2.0) * 0.5).max(52.0);
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 2.0;
                            if paint_theme_segment(
                                ui,
                                palette,
                                "Dark",
                                is_dark,
                                ThemeIcon::Moon,
                                Vec2::new(half_w, 26.0),
                                self.deterministic,
                            )
                            .clicked()
                                && !is_dark
                            {
                                requested_dark = Some(true);
                            }
                            if paint_theme_segment(
                                ui,
                                palette,
                                "Light",
                                !is_dark,
                                ThemeIcon::Sun,
                                Vec2::new(half_w, 26.0),
                                self.deterministic,
                            )
                            .clicked()
                                && is_dark
                            {
                                requested_dark = Some(false);
                            }
                        });
                    });
                    if requested_dark.is_some() {
                        let next = self.config.theme.toggled_dark_light();
                        self.set_theme(ui.ctx(), next);
                    }

                    ui.add_space(10.0);
                    paint_full_width_hairline(ui, panel_clip, palette.border_hairline);
                });
            });
    }

    fn nav_item(
        &mut self,
        ui: &mut Ui,
        palette: &ThemePalette,
        tab: Tab,
        label: &str,
        icon: NavIcon,
        count_badge: Option<usize>,
    ) {
        let selected = self.active_tab == tab;
        let desired = Vec2::new(ui.available_width(), 34.0);
        let (rect, mut resp) = ui.allocate_exact_size(desired, egui::Sense::click());

        if ui.is_rect_visible(rect) {
            let hovered = resp.hovered();
            let pressed = resp.is_pointer_button_down_on();
            let t = if self.deterministic {
                0.0
            } else {
                ui.ctx().animate_bool_with_time(resp.id, hovered, 0.14)
            };

            let active_fill = if palette.is_dark {
                palette.bg_card_elevated
            } else {
                palette.bg_card
            };
            let fill = if selected {
                active_fill
            } else if pressed {
                palette.bg_hover
            } else {
                Color32::TRANSPARENT.lerp_to_gamma(palette.bg_hover, t)
            };
            let stroke = if selected {
                Stroke::new(1.0, palette.border_subtle)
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

            // Crisp 3px inset left accent pill bar on active item.
            if selected {
                let bar = Rect::from_min_size(
                    Pos2::new(rect.left() + 3.0, rect.center().y - 9.0),
                    Vec2::new(3.0, 18.0),
                );
                painter.rect_filled(bar, CornerRadius::same(2), palette.accent);
            }

            // Procedural vector icon.
            let icon_rect = Rect::from_center_size(
                Pos2::new(rect.left() + 20.0, rect.center().y),
                Vec2::splat(13.0),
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
            let icon_bg = if selected {
                active_fill
            } else {
                palette.bg_sidebar.lerp_to_gamma(palette.bg_hover, t)
            };
            paint_nav_icon(painter, icon_rect, icon, icon_color, icon_bg);

            // Single-line label.
            let text_col = if selected {
                palette.text_primary
            } else {
                palette
                    .text_secondary
                    .lerp_to_gamma(palette.text_primary, t)
            };
            let label_rt = if selected {
                theme::text_body(label).strong().color(text_col)
            } else {
                theme::text_body(label).color(text_col)
            };
            let galley = egui::WidgetText::from(label_rt).into_galley(
                ui,
                Some(egui::TextWrapMode::Extend),
                f32::INFINITY,
                egui::TextStyle::Body,
            );
            let text_pos = Pos2::new(rect.left() + 35.0, rect.center().y - galley.size().y * 0.5);
            painter.galley(text_pos, galley, text_col);

            // Quiet right-aligned title count badge.
            if let Some(count) = count_badge {
                let count_str = count.to_string();
                let badge_galley = egui::WidgetText::from(
                    theme::text_mono_caption(count_str).color(palette.text_muted),
                )
                .into_galley(
                    ui,
                    Some(egui::TextWrapMode::Extend),
                    f32::INFINITY,
                    egui::TextStyle::Monospace,
                );
                let badge_w = (badge_galley.size().x + 10.0).max(20.0);
                let badge_h = 18.0;
                let badge_rect = Rect::from_min_size(
                    Pos2::new(
                        rect.right() - 8.0 - badge_w,
                        rect.center().y - badge_h * 0.5,
                    ),
                    Vec2::new(badge_w, badge_h),
                );
                painter.rect(
                    badge_rect,
                    CornerRadius::same(5),
                    palette.bg_inset,
                    Stroke::new(1.0, palette.border_hairline),
                    egui::StrokeKind::Inside,
                );
                let count_pos = badge_rect.center() - badge_galley.size() * 0.5;
                painter.galley(count_pos, badge_galley, palette.text_muted);
            }
        }

        if resp.hovered() {
            resp = resp.on_hover_cursor(egui::CursorIcon::PointingHand);
        }
        if resp.clicked() {
            self.active_tab = tab;
        }
    }
}

fn paint_full_width_hairline(ui: &mut Ui, panel_clip: Rect, color: Color32) {
    let (slot, _) =
        ui.allocate_exact_size(Vec2::new(ui.available_width(), 1.0), egui::Sense::hover());
    let y = slot.center().y;
    ui.painter().line_segment(
        [
            Pos2::new(panel_clip.left(), y),
            Pos2::new(panel_clip.right() - 1.0, y),
        ],
        Stroke::new(1.0, color),
    );
}

fn paint_nav_icon(painter: &Painter, rect: Rect, icon: NavIcon, color: Color32, bg: Color32) {
    let stroke = Stroke::new(1.25, color);
    match icon {
        NavIcon::Library => {
            // 2x2 crisp rounded-square grid.
            let gap = 2.0;
            let cell = (rect.width() - gap) * 0.5;
            let r = CornerRadius::same(1);
            for row in 0..2 {
                for col in 0..2 {
                    let x = rect.left() + (col as f32) * (cell + gap);
                    let y = rect.top() + (row as f32) * (cell + gap);
                    let cell_rect = Rect::from_min_size(Pos2::new(x, y), Vec2::splat(cell));
                    painter.rect_stroke(cell_rect, r, stroke, egui::StrokeKind::Inside);
                }
            }
        }
        NavIcon::Packer => {
            // Isometric hexagon / archive cube.
            let c = rect.center();
            let rad = rect.width().min(rect.height()) * 0.48;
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
            let inner_stroke = Stroke::new(1.1, color);
            painter.line_segment([tl, c], inner_stroke);
            painter.line_segment([tr, c], inner_stroke);
            painter.line_segment([c, bot], inner_stroke);
        }
        NavIcon::Settings => {
            // Three horizontal sliders with staggered circular knobs.
            let rows = [
                (rect.top() + 2.0, 0.30_f32),
                (rect.center().y, 0.72_f32),
                (rect.bottom() - 2.0, 0.42_f32),
            ];
            for (y, frac) in rows {
                painter.line_segment(
                    [Pos2::new(rect.left(), y), Pos2::new(rect.right(), y)],
                    Stroke::new(1.1, color),
                );
                let kx = rect.left() + rect.width() * frac;
                painter.circle(Pos2::new(kx, y), 1.6, bg, Stroke::new(1.1, color));
            }
        }
    }
}

fn paint_theme_segment(
    ui: &mut Ui,
    palette: &ThemePalette,
    label: &str,
    selected: bool,
    icon: ThemeIcon,
    size: Vec2,
    deterministic: bool,
) -> egui::Response {
    let (rect, mut resp) = ui.allocate_exact_size(size, egui::Sense::click());
    if ui.is_rect_visible(rect) {
        let hovered = resp.hovered();
        let t = if deterministic {
            0.0
        } else {
            ui.ctx().animate_bool_with_time(resp.id, hovered, 0.14)
        };

        let raised = if palette.is_dark {
            palette.bg_card_elevated
        } else {
            palette.bg_card
        };
        let fill = if selected {
            raised
        } else {
            Color32::TRANSPARENT.lerp_to_gamma(palette.bg_hover, t)
        };
        let stroke = if selected {
            Stroke::new(1.0, palette.border_subtle)
        } else {
            Stroke::NONE
        };
        let fg = if selected {
            palette.text_primary
        } else {
            palette.text_muted.lerp_to_gamma(palette.text_primary, t)
        };

        let painter = ui.painter();
        painter.rect(
            rect,
            CornerRadius::same(5),
            fill,
            stroke,
            egui::StrokeKind::Inside,
        );

        let rt = if selected {
            theme::text_caption(label).strong().color(fg)
        } else {
            theme::text_caption(label).color(fg)
        };
        let galley = egui::WidgetText::from(rt).into_galley(
            ui,
            Some(egui::TextWrapMode::Extend),
            f32::INFINITY,
            egui::TextStyle::Button,
        );
        let icon_w = 11.0;
        let gap = 5.0;
        let group_w = icon_w + gap + galley.size().x;
        let start_x = rect.center().x - group_w * 0.5;
        let icon_center = Pos2::new(start_x + icon_w * 0.5, rect.center().y);
        paint_theme_icon(painter, icon_center, icon, fg);
        let text_pos = Pos2::new(
            start_x + icon_w + gap,
            rect.center().y - galley.size().y * 0.5,
        );
        painter.galley(text_pos, galley, fg);
    }

    if resp.hovered() {
        resp = resp.on_hover_cursor(egui::CursorIcon::PointingHand);
    }
    resp
}

fn paint_theme_icon(painter: &Painter, center: Pos2, icon: ThemeIcon, color: Color32) {
    match icon {
        ThemeIcon::Moon => {
            // Crisp analytical crescent moon outline (zero kinks, exact tip intersections).
            let r1 = 4.7_f32;
            let r2 = 3.9_f32;
            let d = 2.5_f32;
            let phi = -0.58_f32; // Open toward upper-right (screen +y is down).
            let cos_alpha = ((r1 * r1 + d * d - r2 * r2) / (2.0 * r1 * d)).clamp(-1.0, 1.0);
            let alpha = cos_alpha.acos();
            let beta = (r1 * alpha.sin()).atan2(r1 * cos_alpha - d);
            let cut = Pos2::new(center.x + d * phi.cos(), center.y + d * phi.sin());

            let mut pts = Vec::with_capacity(20);
            // Outer arc from phi + alpha around the back to phi + TAU - alpha.
            let outer_steps = 10;
            let outer_span = TAU - 2.0 * alpha;
            for i in 0..=outer_steps {
                let ang = phi + alpha + outer_span * (i as f32 / outer_steps as f32);
                pts.push(Pos2::new(
                    center.x + r1 * ang.cos(),
                    center.y + r1 * ang.sin(),
                ));
            }
            // Inner concave arc returning from phi + TAU - beta through phi + PI to phi + beta.
            let inner_steps = 8;
            let inner_start = phi + TAU - beta;
            let inner_end = phi + beta;
            for i in 1..inner_steps {
                let frac = i as f32 / inner_steps as f32;
                let ang = inner_start + (inner_end - inner_start) * frac;
                pts.push(Pos2::new(cut.x + r2 * ang.cos(), cut.y + r2 * ang.sin()));
            }
            painter.add(egui::Shape::closed_line(pts, Stroke::new(1.15, color)));
        }
        ThemeIcon::Sun => {
            let stroke = Stroke::new(1.15, color);
            painter.circle_stroke(center, 2.3, stroke);
            for i in 0..8 {
                let ang = (i as f32) * (TAU / 8.0);
                let dir = Vec2::new(ang.cos(), ang.sin());
                painter.line_segment(
                    [center + dir * 3.6, center + dir * 5.2],
                    Stroke::new(1.05, color),
                );
            }
        }
    }
}
