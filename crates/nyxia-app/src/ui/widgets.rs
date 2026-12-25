use egui::{CornerRadius, Margin, ProgressBar, RichText, Stroke, TextEdit, Ui, Vec2};

use crate::jobs::{ActiveJobState, JobCompletion};
use crate::library;
use crate::theme::{self, AnimatedButton, ButtonVariant, ThemeId, ThemePalette};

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
            ui.label(RichText::new(text).size(11.0).color(fg));
        });
}

pub(super) fn accent_button<'a>(label: &'a str, palette: &'a ThemePalette) -> AnimatedButton<'a> {
    theme::animated_accent_button(RichText::new(label).strong(), palette)
}

pub(super) fn danger_button<'a>(label: &'a str, palette: &'a ThemePalette) -> AnimatedButton<'a> {
    theme::animated_danger_button(RichText::new(label).strong(), palette)
}

pub(super) fn toggle_pill_button<'a>(
    label: &'a str,
    selected: bool,
    palette: &'a ThemePalette,
) -> AnimatedButton<'a> {
    theme::animated_pill_button(RichText::new(label).strong(), selected, palette)
}

pub(super) fn theme_swatch_button<'a>(
    theme_id: ThemeId,
    selected: bool,
    active_palette: &'a ThemePalette,
) -> AnimatedButton<'a> {
    let preview = theme_id.palette();
    AnimatedButton::new(
        RichText::new(theme_id.label()).size(11.5).strong(),
        ButtonVariant::Custom {
            fill: preview.bg_card,
            hover_fill: preview.bg_hover,
            active_fill: preview.accent_soft_bg,
            text: preview.text_primary,
            hover_text: preview.text_primary,
            border: if selected {
                active_palette.accent_bright
            } else {
                preview.border
            },
            hover_border: if selected {
                active_palette.accent_bright
            } else {
                preview.accent_bright
            },
            base_stroke: if selected { 2.0 } else { 1.0 },
        },
        active_palette,
    )
    .min_size(Vec2::new(160.0, 28.0))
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

pub(super) fn stat_card(
    ui: &mut Ui,
    palette: &ThemePalette,
    label: &str,
    value: &str,
    sublabel: &str,
    highlight: bool,
) {
    let frame = if highlight {
        theme::accent_card_frame(palette)
    } else {
        theme::card_frame(palette)
    };
    frame
        .inner_margin(Margin::symmetric(13, 11))
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.spacing_mut().item_spacing.y = 3.0;
            ui.label(
                RichText::new(label)
                    .size(10.0)
                    .strong()
                    .color(palette.text_muted),
            );
            ui.label(
                RichText::new(value)
                    .size(20.0)
                    .strong()
                    .color(if highlight {
                        palette.accent_bright
                    } else {
                        palette.text_primary
                    }),
            );
            ui.label(
                RichText::new(sublabel)
                    .size(11.0)
                    .color(palette.text_secondary),
            );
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
            ui.label(
                RichText::new(job.kind.label())
                    .size(15.0)
                    .strong()
                    .color(palette.text_primary),
            );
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
                ui.label(
                    RichText::new(&job.target_label)
                        .size(11.5)
                        .color(palette.text_secondary),
                );
            });
        });

        ui.add_space(8.0);

        let frac = job.progress_fraction();
        let pct = frac * 100.0;
        ui.horizontal(|ui| {
            let bar_w = (ui.available_width() - 68.0).max(160.0);
            ui.add(
                ProgressBar::new(frac)
                    .desired_width(bar_w)
                    .desired_height(18.0)
                    .fill(palette.accent)
                    .animate(false),
            );
            ui.label(
                RichText::new(format!("{pct:5.1}%"))
                    .size(14.5)
                    .strong()
                    .color(palette.accent_bright),
            );
        });

        ui.add_space(10.0);

        ui.columns(4, |cols| {
            stat_card(
                &mut cols[0],
                palette,
                "PROCESSED",
                &library::format_iec_bytes(job.snapshot.bytes_done),
                &format!("of {}", library::format_iec_bytes(job.snapshot.bytes_total)),
                false,
            );
            stat_card(
                &mut cols[1],
                palette,
                "THROUGHPUT",
                &format!("{:.1} MB/s", job.mb_per_sec),
                "Multi-threaded pipeline",
                false,
            );
            stat_card(
                &mut cols[2],
                palette,
                "SPACE SAVED",
                &format!("{:.1}%", job.space_saved_pct),
                &format!(
                    "{} written",
                    library::format_iec_bytes(job.snapshot.written_bytes)
                ),
                true,
            );
            stat_card(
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
            );
        });

        ui.add_space(8.0);
        ui.label(
            RichText::new(&job.status_message)
                .size(12.0)
                .color(palette.text_secondary),
        );
    });
}
