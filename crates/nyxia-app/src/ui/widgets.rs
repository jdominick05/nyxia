use egui::{
    Color32, CornerRadius, Margin, Pos2, ProgressBar, Rect, RichText, Stroke, TextEdit, Ui, Vec2,
};

use crate::jobs::{ActiveJobState, JobCompletion};
use crate::library;
use crate::theme::{self, AnimatedButton, ThemeId, ThemePalette};

pub(super) fn status_pill(ui: &mut egui::Ui, palette: &ThemePalette, text: &str, warn: bool) {
    let (bg, border, fg) = if warn {
        (
            palette.badge_warn_bg,
            palette.badge_warn_border,
            palette.badge_warn_fg,
        )
    } else {
        (palette.badge_ok_bg, palette.accent, palette.badge_ok_fg)
    };
    egui::Frame::NONE
        .fill(bg)
        .stroke(Stroke::new(1.0, border))
        .corner_radius(CornerRadius::same(6))
        .inner_margin(Margin::symmetric(8, 3))
        .show(ui, |ui| {
            ui.label(theme::text_badge(text).strong().color(fg));
        });
}

#[allow(dead_code)]
pub(super) fn primary_button<'a>(label: &'a str, palette: &'a ThemePalette) -> AnimatedButton<'a> {
    theme::animated_primary_button(RichText::new(label).strong(), palette)
}

pub(super) fn accent_button<'a>(label: &'a str, palette: &'a ThemePalette) -> AnimatedButton<'a> {
    theme::animated_accent_button(RichText::new(label).strong(), palette)
}

#[allow(dead_code)]
pub(super) fn ghost_button<'a>(label: &'a str, palette: &'a ThemePalette) -> AnimatedButton<'a> {
    theme::animated_ghost_button(RichText::new(label), palette)
}

pub(super) fn danger_button<'a>(label: &'a str, palette: &'a ThemePalette) -> AnimatedButton<'a> {
    theme::animated_danger_button(RichText::new(label).strong(), palette)
}

#[allow(dead_code)]
pub(super) fn toggle_pill_button<'a>(
    label: &'a str,
    selected: bool,
    palette: &'a ThemePalette,
) -> AnimatedButton<'a> {
    theme::animated_pill_button(RichText::new(label).strong(), selected, palette)
}

/// Tactile miniature UI window preview card for selecting a [`ThemeId`].
pub(super) struct ThemeSwatch<'a> {
    theme_id: ThemeId,
    selected: bool,
    active_palette: &'a ThemePalette,
}

impl egui::Widget for ThemeSwatch<'_> {
    fn ui(self, ui: &mut Ui) -> egui::Response {
        let width = ui.available_width().max(168.0);
        let desired = Vec2::new(width, 74.0);
        let (rect, mut resp) = ui.allocate_exact_size(desired, egui::Sense::click());

        if ui.is_rect_visible(rect) {
            let preview = self.theme_id.palette();
            let hovered = ui.is_enabled() && resp.hovered();
            let pressed = ui.is_enabled() && resp.is_pointer_button_down_on();
            let deterministic = ui.style().animation_time == 0.0;
            let t = if deterministic {
                0.0
            } else {
                ui.ctx().animate_bool_with_time(resp.id, hovered, 0.14)
            };

            let rest_fill = if self.active_palette.is_dark {
                self.active_palette.bg_card_elevated
            } else {
                self.active_palette.bg_card
            };
            let fill = if pressed {
                self.active_palette.bg_inset
            } else {
                rest_fill.lerp_to_gamma(self.active_palette.bg_hover, t)
            };
            let (stroke_w, border_col) = if self.selected {
                (
                    2.0,
                    self.active_palette
                        .accent
                        .lerp_to_gamma(self.active_palette.accent_bright, t),
                )
            } else {
                (
                    1.0,
                    self.active_palette
                        .border_subtle
                        .lerp_to_gamma(self.active_palette.border, t),
                )
            };

            let painter = ui.painter();
            painter.rect(
                rect,
                CornerRadius::same(8),
                fill,
                Stroke::new(stroke_w, border_col),
                egui::StrokeKind::Inside,
            );

            // Top miniature UI window preview.
            let preview_rect = Rect::from_min_max(
                Pos2::new(rect.left() + 7.0, rect.top() + 7.0),
                Pos2::new(rect.right() - 7.0, rect.top() + 45.0),
            );
            let preview_radius = CornerRadius::same(5);
            painter.rect_filled(preview_rect, preview_radius, preview.bg_canvas);

            // Miniature left sidebar inside the preview window.
            let mini_sidebar_w = (preview_rect.width() * 0.27).round();
            let mini_sidebar = Rect::from_min_max(
                preview_rect.min,
                Pos2::new(preview_rect.left() + mini_sidebar_w, preview_rect.bottom()),
            );
            painter.rect_filled(
                mini_sidebar,
                CornerRadius {
                    nw: 5,
                    sw: 5,
                    ne: 0,
                    se: 0,
                },
                preview.bg_sidebar,
            );
            painter.line_segment(
                [
                    Pos2::new(mini_sidebar.right(), preview_rect.top() + 1.0),
                    Pos2::new(mini_sidebar.right(), preview_rect.bottom() - 1.0),
                ],
                Stroke::new(1.0, preview.border_hairline),
            );

            // Two miniature sidebar nav lines (top one highlighted in preview.accent).
            let nav_pad = 5.0;
            let nav_max_w = (mini_sidebar.width() - nav_pad * 2.0).max(8.0);
            let nav_top = Rect::from_min_size(
                Pos2::new(mini_sidebar.left() + nav_pad, mini_sidebar.top() + 7.0),
                Vec2::new(nav_max_w * 0.85, 3.0),
            );
            painter.rect_filled(nav_top, CornerRadius::same(1), preview.accent);
            let nav_second = Rect::from_min_size(
                Pos2::new(mini_sidebar.left() + nav_pad, mini_sidebar.top() + 13.0),
                Vec2::new(nav_max_w * 0.62, 2.5),
            );
            painter.rect_filled(
                nav_second,
                CornerRadius::same(1),
                preview.text_muted.lerp_to_gamma(preview.bg_sidebar, 0.35),
            );

            // Miniature canvas top bar + accent dot + 3 miniature card tiles.
            let mini_canvas = Rect::from_min_max(
                Pos2::new(mini_sidebar.right() + 1.0, preview_rect.top()),
                preview_rect.max,
            );
            let header_bar = Rect::from_min_size(
                Pos2::new(mini_canvas.left() + 6.0, mini_canvas.top() + 7.0),
                Vec2::new(((mini_canvas.width() - 20.0) * 0.36).max(12.0), 2.5),
            );
            painter.rect_filled(
                header_bar,
                CornerRadius::same(1),
                preview.text_muted.lerp_to_gamma(preview.bg_canvas, 0.45),
            );
            painter.circle_filled(
                Pos2::new(mini_canvas.right() - 7.0, mini_canvas.top() + 8.5),
                2.3,
                preview.accent,
            );

            let tile_pad_x = 6.0;
            let tile_gap = 4.0;
            let tile_top = mini_canvas.top() + 15.0;
            let tile_bottom = mini_canvas.bottom() - 5.0;
            let total_tiles_w = (mini_canvas.width() - tile_pad_x * 2.0 - tile_gap * 2.0).max(18.0);
            let tile_w = total_tiles_w / 3.0;
            for i in 0..3 {
                let x = mini_canvas.left() + tile_pad_x + (i as f32) * (tile_w + tile_gap);
                let tile_rect =
                    Rect::from_min_max(Pos2::new(x, tile_top), Pos2::new(x + tile_w, tile_bottom));
                let tile_border = if i == 0 && self.selected {
                    preview.accent
                } else {
                    preview.border_subtle
                };
                painter.rect(
                    tile_rect,
                    CornerRadius::same(2),
                    preview.bg_card,
                    Stroke::new(1.0, tile_border),
                    egui::StrokeKind::Inside,
                );
            }

            // Crisp bezel around the miniature window (muted neutral bezel for light previews in dark UI).
            let bezel = if !preview.is_dark && self.active_palette.is_dark {
                Stroke::new(1.5, Color32::from_rgb(108, 114, 124))
            } else {
                Stroke::new(1.0, preview.border_subtle)
            };
            painter.rect_stroke(
                preview_rect,
                preview_radius,
                bezel,
                egui::StrokeKind::Inside,
            );

            // Bottom label strip: accent dot + theme name + active checkmark circle.
            let strip_cy = (preview_rect.bottom() + rect.bottom()) * 0.5;
            let dot_center = Pos2::new(rect.left() + 12.0, strip_cy);
            painter.circle_filled(dot_center, 3.0, preview.accent);

            let text_left = rect.left() + 20.0;
            let right_limit = if self.selected {
                rect.right() - 25.0
            } else {
                rect.right() - 8.0
            };
            let label_col = if self.selected {
                self.active_palette.text_primary
            } else {
                self.active_palette
                    .text_secondary
                    .lerp_to_gamma(self.active_palette.text_primary, t)
            };
            let label_rt = if self.selected {
                theme::text_caption(self.theme_id.label())
                    .strong()
                    .color(label_col)
            } else {
                theme::text_caption(self.theme_id.label()).color(label_col)
            };
            let galley = egui::WidgetText::from(label_rt).into_galley(
                ui,
                Some(egui::TextWrapMode::Truncate),
                (right_limit - text_left).max(40.0),
                egui::TextStyle::Body,
            );
            let text_pos = Pos2::new(text_left, strip_cy - galley.size().y * 0.5);
            painter.galley(text_pos, galley, label_col);

            if self.selected {
                let check_center = Pos2::new(rect.right() - 14.0, strip_cy);
                painter.circle_filled(check_center, 7.0, self.active_palette.accent);
                let check_stroke = Stroke::new(1.6, self.active_palette.accent_text);
                let p0 = Pos2::new(check_center.x - 3.0, check_center.y + 0.2);
                let p1 = Pos2::new(check_center.x - 0.8, check_center.y + 2.4);
                let p2 = Pos2::new(check_center.x + 3.2, check_center.y - 2.3);
                painter.line_segment([p0, p1], check_stroke);
                painter.line_segment([p1, p2], check_stroke);
            }
        }

        if ui.is_enabled() && resp.hovered() {
            resp = resp.on_hover_cursor(egui::CursorIcon::PointingHand);
        }
        resp
    }
}

pub(super) fn theme_swatch_button<'a>(
    theme_id: ThemeId,
    selected: bool,
    active_palette: &'a ThemePalette,
) -> ThemeSwatch<'a> {
    ThemeSwatch {
        theme_id,
        selected,
        active_palette,
    }
}

/// Single-line `TextEdit` with a reliable cross-platform right-click context
/// menu (`Paste`, `Copy`, `Clear`) alongside standard `Ctrl+V`/`C`/`X`/`A`.
pub(super) fn text_input_with_menu(
    ui: &mut Ui,
    palette: &ThemePalette,
    buf: &mut String,
    width: f32,
    hint: &str,
    password: bool,
) -> egui::Response {
    let resp = ui.add(
        TextEdit::singleline(buf)
            .desired_width(width)
            .hint_text(hint)
            .password(password),
    );
    let edit_id = resp.id;
    resp.context_menu(|ui| {
        if ui
            .add(theme::animated_small_button("Paste", palette))
            .clicked()
        {
            if let Some(pasted) = read_clipboard_text() {
                paste_into_text_edit(ui.ctx(), edit_id, buf, &pasted);
            }
            ui.close();
        }
        if !password
            && ui
                .add(theme::animated_small_button("Copy", palette))
                .clicked()
        {
            let copied = copy_from_text_edit(ui.ctx(), edit_id, buf);
            ui.ctx().copy_text(copied);
            ui.close();
        }
        if ui
            .add(theme::animated_small_button("Clear", palette))
            .clicked()
        {
            buf.clear();
            ui.close();
        }
    });
    resp
}

fn char_to_byte_idx(s: &str, char_idx: usize) -> usize {
    s.char_indices()
        .nth(char_idx)
        .map_or(s.len(), |(byte_idx, _)| byte_idx)
}

fn paste_into_text_edit(ctx: &egui::Context, id: egui::Id, buf: &mut String, pasted: &str) {
    if let Some(mut state) = TextEdit::load_state(ctx, id)
        && let Some(range) = state.cursor.char_range()
    {
        let [start_c, end_c] = range.sorted_cursors();
        let start_u: usize = start_c.index.into();
        let end_u: usize = end_c.index.into();
        let start_b = char_to_byte_idx(buf, start_u);
        let end_b = char_to_byte_idx(buf, end_u);
        buf.replace_range(start_b..end_b, pasted);
        let new_char_idx = start_u + pasted.chars().count();
        let new_c = egui::text::CCursor::new(new_char_idx);
        state
            .cursor
            .set_char_range(Some(egui::text::CCursorRange::one(new_c)));
        state.store(ctx, id);
    } else {
        *buf = pasted.to_string();
    }
}

fn copy_from_text_edit(ctx: &egui::Context, id: egui::Id, buf: &str) -> String {
    if let Some(state) = TextEdit::load_state(ctx, id)
        && let Some(range) = state.cursor.char_range()
        && !range.is_empty()
    {
        let [start_c, end_c] = range.sorted_cursors();
        let start_b = char_to_byte_idx(buf, start_c.index.into());
        let end_b = char_to_byte_idx(buf, end_c.index.into());
        return buf[start_b..end_b].to_string();
    }
    buf.to_string()
}

fn read_clipboard_text() -> Option<String> {
    let mut cb = arboard::Clipboard::new().ok()?;
    let text = cb.get_text().ok()?;
    let cleaned = text.trim_matches(|c| c == '\r' || c == '\n').to_string();
    Some(cleaned)
}

fn flat_metric_column(
    ui: &mut Ui,
    palette: &ThemePalette,
    label: &str,
    value: &str,
    sublabel: &str,
    highlight: bool,
    with_left_divider: bool,
) {
    let col_rect = ui.max_rect();
    if with_left_divider {
        let x = col_rect.left() - 5.0;
        ui.painter().line_segment(
            [
                Pos2::new(x, col_rect.top() + 3.0),
                Pos2::new(x, col_rect.top() + 52.0),
            ],
            Stroke::new(1.0, palette.border_hairline),
        );
    }
    egui::Frame::NONE
        .inner_margin(Margin {
            left: if with_left_divider { 8 } else { 0 },
            right: 4,
            top: 2,
            bottom: 2,
        })
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.spacing_mut().item_spacing.y = 3.0;
            ui.label(theme::text_badge(label).strong().color(palette.text_muted));
            ui.label(theme::text_mono_stat(value).color(if highlight {
                palette.accent_bright
            } else {
                palette.text_primary
            }));
            ui.label(theme::text_caption(sublabel).color(palette.text_secondary));
        });
}

pub(super) fn render_job_progress_card(ui: &mut Ui, palette: &ThemePalette, job: &ActiveJobState) {
    let frame = match &job.finished {
        Some(JobCompletion::Error(_)) => egui::Frame::NONE
            .fill(palette.badge_err_bg)
            .stroke(Stroke::new(1.0, palette.danger))
            .corner_radius(CornerRadius::same(10))
            .inner_margin(Margin::same(14)),
        _ => theme::accent_card_frame(palette),
    };

    frame.show(ui, |ui| {
        ui.set_min_width(ui.available_width());

        ui.horizontal(|ui| {
            ui.label(theme::text_section_title(job.kind.label()).color(palette.text_primary));
            let (badge_label, bg, fg, border) = match &job.finished {
                None => (
                    "RUNNING",
                    palette.accent_soft_bg,
                    palette.accent_bright,
                    palette.accent,
                ),
                Some(JobCompletion::Success(_)) => (
                    "COMPLETE",
                    palette.accent_soft_bg,
                    palette.accent_soft,
                    palette.accent,
                ),
                Some(JobCompletion::Cancelled) => (
                    "CANCELED",
                    palette.badge_warn_bg,
                    palette.badge_warn_fg,
                    palette.badge_warn_border,
                ),
                Some(JobCompletion::Error(_)) => (
                    "FAILED",
                    palette.badge_err_bg,
                    palette.danger,
                    palette.danger,
                ),
            };
            theme::pill_badge(ui, badge_label, bg, fg, border);

            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(theme::text_mono_caption(&job.target_label).color(palette.text_secondary));
            });
        });

        ui.add_space(10.0);

        let frac = job.progress_fraction();
        let pct = frac * 100.0;
        ui.horizontal(|ui| {
            let bar_w = (ui.available_width() - 62.0).max(160.0);
            ui.add(
                ProgressBar::new(frac)
                    .desired_width(bar_w)
                    .desired_height(10.0)
                    .fill(palette.accent)
                    .animate(false),
            );
            ui.label(theme::text_mono_emphasis(format!("{pct:5.1}%")).color(palette.accent_bright));
        });

        ui.add_space(10.0);
        let (sep_rect, _) =
            ui.allocate_exact_size(Vec2::new(ui.available_width(), 1.0), egui::Sense::hover());
        ui.painter().line_segment(
            [
                Pos2::new(sep_rect.left(), sep_rect.center().y),
                Pos2::new(sep_rect.right(), sep_rect.center().y),
            ],
            Stroke::new(1.0, palette.border_hairline),
        );
        ui.add_space(10.0);

        ui.columns(4, |cols| {
            flat_metric_column(
                &mut cols[0],
                palette,
                "PROCESSED",
                &library::format_iec_bytes(job.snapshot.bytes_done),
                &format!("of {}", library::format_iec_bytes(job.snapshot.bytes_total)),
                false,
                false,
            );
            flat_metric_column(
                &mut cols[1],
                palette,
                "THROUGHPUT",
                &format!("{:.1} MB/s", job.mb_per_sec),
                "Multi-threaded pipeline",
                false,
                true,
            );
            flat_metric_column(
                &mut cols[2],
                palette,
                "SPACE SAVED",
                &format!("{:.1}%", job.space_saved_pct),
                &format!(
                    "{} written",
                    library::format_iec_bytes(job.snapshot.written_bytes)
                ),
                true,
                true,
            );
            flat_metric_column(
                &mut cols[3],
                palette,
                "ETA",
                &job.eta_text,
                &format!(
                    "{} / {}",
                    job.snapshot.files_done,
                    library::format_count(job.snapshot.files_total, "file", "files")
                ),
                false,
                true,
            );
        });

        ui.add_space(10.0);
        ui.label(theme::text_caption(&job.status_message).color(palette.text_secondary));
    });
}
