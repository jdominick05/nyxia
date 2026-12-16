//! Obsidian-and-emerald Nyxia visual theme matching `docs/assets/nyxia-banner.svg`.

use egui::{Color32, CornerRadius, Frame, Margin, Painter, Pos2, Rect, Stroke, Vec2, Visuals};

pub const BG_OBSIDIAN: Color32 = Color32::from_rgb(7, 11, 10); // #070b0a
pub const BG_SIDEBAR: Color32 = Color32::from_rgb(10, 16, 14); // #0a100e
pub const BG_SURFACE: Color32 = Color32::from_rgb(13, 20, 18); // #0d1412
pub const BG_SURFACE_ELEVATED: Color32 = Color32::from_rgb(18, 29, 25); // #121d19
pub const BG_INPUT: Color32 = Color32::from_rgb(8, 13, 12); // #080d0c

pub const BORDER_SUBTLE: Color32 = Color32::from_rgb(28, 48, 41);
pub const BORDER_EMERALD: Color32 = Color32::from_rgb(16, 138, 98);

pub const EMERALD: Color32 = Color32::from_rgb(16, 185, 129); // #10b981
pub const EMERALD_BRIGHT: Color32 = Color32::from_rgb(52, 211, 153); // #34d399
pub const EMERALD_SOFT: Color32 = Color32::from_rgb(110, 231, 183); // #6ee7b7
pub const EMERALD_DARK_FILL: Color32 = Color32::from_rgb(5, 46, 35); // #052e23

pub const TEXT_PRIMARY: Color32 = Color32::from_rgb(241, 245, 249); // #f1f5f9
pub const TEXT_SECONDARY: Color32 = Color32::from_rgb(203, 213, 225); // #cbd5e1
pub const TEXT_MUTED: Color32 = Color32::from_rgb(148, 163, 184); // #94a3b8

pub const AMBER: Color32 = Color32::from_rgb(245, 158, 11); // #f59e0b
pub const AMBER_DARK_FILL: Color32 = Color32::from_rgb(46, 31, 8);
pub const RED: Color32 = Color32::from_rgb(239, 68, 68); // #ef4444
pub const RED_DARK_FILL: Color32 = Color32::from_rgb(52, 16, 18);

/// Apply the obsidian-and-emerald Nyxia visual theme to `ctx`.
pub fn apply_nyxia_theme(ctx: &egui::Context, deterministic: bool) {
    let mut style = (*ctx.global_style()).clone();
    if deterministic {
        style.animation_time = 0.0;
    }
    style.spacing.item_spacing = Vec2::new(10.0, 8.0);
    style.spacing.button_padding = Vec2::new(12.0, 6.0);
    style.spacing.window_margin = Margin::same(14);
    style.spacing.interact_size.y = 26.0;

    let mut v = Visuals::dark();
    v.dark_mode = true;
    v.override_text_color = Some(TEXT_PRIMARY);
    v.weak_text_color = Some(TEXT_MUTED);
    v.panel_fill = BG_OBSIDIAN;
    v.window_fill = BG_SURFACE;
    v.window_stroke = Stroke::new(1.0, BORDER_EMERALD);
    v.window_corner_radius = CornerRadius::same(10);
    v.faint_bg_color = BG_SURFACE;
    v.extreme_bg_color = BG_INPUT;
    v.text_edit_bg_color = Some(BG_INPUT);
    v.hyperlink_color = EMERALD_BRIGHT;
    v.warn_fg_color = AMBER;
    v.error_fg_color = RED;
    v.selection.bg_fill = EMERALD_DARK_FILL;
    v.selection.stroke = Stroke::new(1.0, EMERALD);
    v.slider_trailing_fill = true;

    v.widgets.noninteractive.bg_fill = BG_SURFACE;
    v.widgets.noninteractive.weak_bg_fill = BG_SURFACE;
    v.widgets.noninteractive.bg_stroke = Stroke::new(1.0, BORDER_SUBTLE);
    v.widgets.noninteractive.fg_stroke = Stroke::new(1.0, TEXT_SECONDARY);
    v.widgets.noninteractive.corner_radius = CornerRadius::same(7);

    v.widgets.inactive.bg_fill = BG_SURFACE_ELEVATED;
    v.widgets.inactive.weak_bg_fill = BG_SURFACE_ELEVATED;
    v.widgets.inactive.bg_stroke = Stroke::new(1.0, BORDER_SUBTLE);
    v.widgets.inactive.fg_stroke = Stroke::new(1.0, TEXT_PRIMARY);
    v.widgets.inactive.corner_radius = CornerRadius::same(7);

    v.widgets.hovered.bg_fill = Color32::from_rgb(20, 44, 36);
    v.widgets.hovered.weak_bg_fill = Color32::from_rgb(20, 44, 36);
    v.widgets.hovered.bg_stroke = Stroke::new(1.0, EMERALD);
    v.widgets.hovered.fg_stroke = Stroke::new(1.2, TEXT_PRIMARY);
    v.widgets.hovered.corner_radius = CornerRadius::same(7);

    v.widgets.active.bg_fill = EMERALD_DARK_FILL;
    v.widgets.active.weak_bg_fill = EMERALD_DARK_FILL;
    v.widgets.active.bg_stroke = Stroke::new(1.5, EMERALD_BRIGHT);
    v.widgets.active.fg_stroke = Stroke::new(1.5, EMERALD_SOFT);
    v.widgets.active.corner_radius = CornerRadius::same(7);

    style.visuals = v;
    ctx.set_global_style(style);
}

/// Standard surface card frame.
#[must_use]
pub fn card_frame() -> Frame {
    Frame::NONE
        .fill(BG_SURFACE)
        .stroke(Stroke::new(1.0, BORDER_SUBTLE))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::same(14))
}

/// Highlighted emerald-bordered card frame.
#[must_use]
pub fn accent_card_frame() -> Frame {
    Frame::NONE
        .fill(BG_SURFACE_ELEVATED)
        .stroke(Stroke::new(1.0, BORDER_EMERALD))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::same(14))
}

/// Render a rounded status pill badge.
pub fn pill_badge(ui: &mut egui::Ui, label: &str, fill: Color32, text: Color32, border: Color32) {
    Frame::NONE
        .fill(fill)
        .stroke(Stroke::new(1.0, border))
        .corner_radius(CornerRadius::same(12))
        .inner_margin(Margin::symmetric(8, 3))
        .show(ui, |ui| {
            ui.label(egui::RichText::new(label).size(11.0).strong().color(text));
        });
}

/// Paint the hexagonal obsidian-and-emerald `NX` monogram matching `docs/assets/nyxia-banner.svg`.
pub fn paint_nx_badge(ui: &mut egui::Ui, size: f32) -> Rect {
    let (rect, _) = ui.allocate_exact_size(Vec2::splat(size), egui::Sense::hover());
    paint_hexagon_monogram(ui.painter(), rect);
    rect
}

fn paint_hexagon_monogram(painter: &Painter, rect: Rect) {
    let c = rect.center();
    let r = rect.width().min(rect.height()) * 0.46;
    let dx = r * 0.866_025_4;
    let dy = r * 0.5;
    let hex = vec![
        Pos2::new(c.x, c.y - r),
        Pos2::new(c.x + dx, c.y - dy),
        Pos2::new(c.x + dx, c.y + dy),
        Pos2::new(c.x, c.y + r),
        Pos2::new(c.x - dx, c.y + dy),
        Pos2::new(c.x - dx, c.y - dy),
    ];
    painter.add(egui::Shape::convex_polygon(
        hex,
        Color32::from_rgb(13, 23, 20),
        Stroke::new(1.8, EMERALD),
    ));

    // Geometric "NX" strokes centered inside the hexagon.
    let s = r * 0.48;
    let n_left = c.x - s * 0.92;
    let n_right = c.x - s * 0.18;
    let top = c.y - s * 0.58;
    let bot = c.y + s * 0.58;
    let n_stroke = Stroke::new(2.3, TEXT_PRIMARY);
    painter.line_segment([Pos2::new(n_left, bot), Pos2::new(n_left, top)], n_stroke);
    painter.line_segment([Pos2::new(n_left, top), Pos2::new(n_right, bot)], n_stroke);
    painter.line_segment([Pos2::new(n_right, bot), Pos2::new(n_right, top)], n_stroke);

    let x_left = c.x + s * 0.14;
    let x_right = c.x + s * 0.92;
    let x_stroke = Stroke::new(2.4, EMERALD_BRIGHT);
    painter.line_segment([Pos2::new(x_left, top), Pos2::new(x_right, bot)], x_stroke);
    painter.line_segment([Pos2::new(x_right, top), Pos2::new(x_left, bot)], x_stroke);
}
