//! Integrated borderless window chrome for the Nyxia desktop launcher.
//!
//! Renders the seamless top drag strip, flush top-right procedural vector window
//! controls (`Minimize`, `Maximize`/`Restore`, `Close`), borderless edge/corner
//! resize handles (strictly excluding the top-right window control cluster), and
//! best-effort Windows 11 DWM rounded corners with a theme-matched curved outer
//! border (falling back to a crisp `1px` `border_subtle` foreground stroke on
//! Windows 10, Linux, and macOS).

use egui::{
    Color32, CornerRadius, CursorIcon, Id, LayerId, Margin, Order, Painter, PointerButton, Pos2,
    Rect, ResizeDirection, Response, Sense, Shape, Stroke, StrokeKind, Ui, Vec2, ViewportCommand,
};

use super::NyxiaApp;
use crate::theme::{ThemeId, ThemePalette};

/// Fixed logical height of the seamless integrated top chrome strip.
pub(super) const CHROME_BAR_HEIGHT: f32 = 30.0;

const MINIMIZE_BUTTON_WIDTH: f32 = 38.0;
const MAXIMIZE_BUTTON_WIDTH: f32 = 38.0;
const CLOSE_BUTTON_WIDTH: f32 = 42.0;
const WINDOW_CONTROLS_WIDTH: f32 =
    MINIMIZE_BUTTON_WIDTH + MAXIMIZE_BUTTON_WIDTH + CLOSE_BUTTON_WIDTH;

const RESIZE_EDGE_THICKNESS: f32 = 4.0;
const RESIZE_CORNER_SIZE: f32 = 7.0;

const CLOSE_HOVER_FILL: Color32 = Color32::from_rgb(220, 38, 38);
const CLOSE_PRESSED_FILL: Color32 = Color32::from_rgb(185, 28, 28);

/// Cached native borderless window chrome state stored on [`NyxiaApp`].
///
/// Ensures platform FFI is only invoked on the first live frame or when
/// `(is_maximized, theme)` changes, rather than every repaint.
#[derive(Debug, Default)]
pub(super) struct WindowChromeState {
    #[cfg(windows)]
    launcher_hwnd: Option<usize>,
    last_applied: Option<(bool, ThemeId)>,
    dwm_rounded_active: bool,
}

impl WindowChromeState {
    /// Synchronize native window chrome attributes when `(is_maximized, theme)` changes.
    fn sync_native_chrome(&mut self, is_maximized: bool, palette: &ThemePalette) {
        let desired = (is_maximized, palette.source_theme);
        if self.last_applied == Some(desired) {
            return;
        }

        #[cfg(windows)]
        {
            if let Some(hwnd) = self.launcher_hwnd
                && !win32_dwm::is_valid_window(hwnd)
            {
                self.launcher_hwnd = None;
                self.dwm_rounded_active = false;
            }
            if self.launcher_hwnd.is_none() {
                self.launcher_hwnd = win32_dwm::find_launcher_hwnd();
            }
            if let Some(hwnd) = self.launcher_hwnd {
                self.dwm_rounded_active =
                    win32_dwm::apply_dwm_chrome(hwnd, is_maximized, palette.border_subtle);
                self.last_applied = Some(desired);
            }
        }

        #[cfg(not(windows))]
        {
            let _ = palette;
            self.dwm_rounded_active = false;
            self.last_applied = Some(desired);
        }
    }

    /// Returns `true` when Windows 11 DWM rounded corners are active for the launcher window.
    #[must_use]
    const fn dwm_rounded_active(&self) -> bool {
        self.dwm_rounded_active
    }
}

/// Convert an [`egui::Color32`] into a Win32 `COLORREF` (`0x00BBGGRR`).
#[cfg(any(windows, test))]
#[must_use]
pub(crate) const fn colorref_from_color32(color: Color32) -> u32 {
    (color.r() as u32) | ((color.g() as u32) << 8) | ((color.b() as u32) << 16)
}

/// Query whether the active viewport is currently maximized.
#[must_use]
pub(super) fn is_viewport_maximized(ctx: &egui::Context) -> bool {
    ctx.input(|i| i.viewport().maximized.unwrap_or(false))
}

/// Attach native borderless window dragging and double-click maximize toggle to `rect`.
///
/// Shared across the top chrome strip, the sidebar brand header band, and the
/// Settings rail top band so dragging anywhere across the top chrome feels native.
pub(super) fn attach_window_drag_area(ui: &mut Ui, rect: Rect, id: Id) -> Response {
    let resp = ui.interact(rect, id, Sense::click_and_drag());
    if resp.double_clicked_by(PointerButton::Primary) {
        let maximized = is_viewport_maximized(ui.ctx());
        ui.ctx()
            .send_viewport_cmd(ViewportCommand::Maximized(!maximized));
    } else if resp.drag_started_by(PointerButton::Primary) {
        ui.ctx().send_viewport_cmd(ViewportCommand::StartDrag);
    }
    resp
}

/// Compute the invisible borderless resize handle rectangles for `viewport`.
///
/// The top-right `118×30px` window-control cluster (`Minimize`, `Maximize`/`Restore`,
/// `Close`) is strictly excluded from every handle: `North` stops at the left edge of
/// `Minimize`, `East` begins below `CHROME_BAR_HEIGHT`, and no `NorthEast` handle is
/// placed over `Close` so clicks on any window button (including the top-right corner)
/// are never intercepted by a resize area.
#[must_use]
fn resize_handle_rects(viewport: Rect) -> [(ResizeDirection, Rect); 7] {
    let l = viewport.left();
    let r = viewport.right();
    let t = viewport.top();
    let b = viewport.bottom();
    let c = RESIZE_CORNER_SIZE;
    let e = RESIZE_EDGE_THICKNESS;
    let north_right = (r - WINDOW_CONTROLS_WIDTH - 1.0).max(l + c);
    let east_top = (t + CHROME_BAR_HEIGHT + 1.0).min(b - c);

    [
        (
            ResizeDirection::NorthWest,
            Rect::from_min_max(Pos2::new(l, t), Pos2::new(l + c, t + c)),
        ),
        (
            ResizeDirection::SouthWest,
            Rect::from_min_max(Pos2::new(l, b - c), Pos2::new(l + c, b)),
        ),
        (
            ResizeDirection::SouthEast,
            Rect::from_min_max(Pos2::new(r - c, b - c), Pos2::new(r, b)),
        ),
        (
            ResizeDirection::North,
            Rect::from_min_max(Pos2::new(l + c, t), Pos2::new(north_right, t + e)),
        ),
        (
            ResizeDirection::South,
            Rect::from_min_max(Pos2::new(l + c, b - e), Pos2::new(r - c, b)),
        ),
        (
            ResizeDirection::West,
            Rect::from_min_max(Pos2::new(l, t + c), Pos2::new(l + e, b - c)),
        ),
        (
            ResizeDirection::East,
            Rect::from_min_max(Pos2::new(r - e, east_top), Pos2::new(r, b - c)),
        ),
    ]
}

/// Resolve the borderless resize direction at `pos` inside `viewport`.
///
/// Returns `None` everywhere when `is_maximized` is `true`, outside `viewport`, in the
/// window interior, or anywhere inside the top-right `118×30px` window button cluster.
#[cfg(test)]
#[must_use]
pub(crate) fn resolve_resize_direction(
    pos: Pos2,
    viewport: Rect,
    is_maximized: bool,
) -> Option<ResizeDirection> {
    if is_maximized
        || viewport.width() < RESIZE_CORNER_SIZE * 2.0 + 2.0
        || viewport.height() < RESIZE_CORNER_SIZE * 2.0 + 2.0
        || !viewport.contains(pos)
    {
        return None;
    }

    for (dir, rect) in resize_handle_rects(viewport) {
        if rect.width() > 0.0 && rect.height() > 0.0 && rect.contains(pos) {
            return Some(dir);
        }
    }
    None
}

#[must_use]
const fn resize_cursor_icon(dir: ResizeDirection) -> CursorIcon {
    match dir {
        ResizeDirection::North | ResizeDirection::South => CursorIcon::ResizeVertical,
        ResizeDirection::East | ResizeDirection::West => CursorIcon::ResizeHorizontal,
        ResizeDirection::NorthWest | ResizeDirection::SouthEast => CursorIcon::ResizeNwSe,
        ResizeDirection::NorthEast | ResizeDirection::SouthWest => CursorIcon::ResizeNeSw,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WindowControlKind {
    Minimize,
    MaximizeRestore,
    Close,
}

impl NyxiaApp {
    /// Render the seamless `30px` top chrome strip with flush top-right vector window controls.
    ///
    /// Drawn in both live and deterministic modes so CI golden PNGs and documentation
    /// previews exercise and guard the borderless chrome appearance.
    pub(super) fn render_window_chrome_bar(&mut self, ui: &mut Ui, palette: &ThemePalette) {
        let deterministic = self.deterministic;
        let is_maximized = !deterministic && is_viewport_maximized(ui.ctx());

        egui::Panel::top("nyxia_window_chrome")
            .resizable(false)
            .exact_size(CHROME_BAR_HEIGHT)
            .show_separator_line(false)
            .frame(
                egui::Frame::NONE
                    .fill(palette.bg_canvas)
                    .inner_margin(Margin::ZERO),
            )
            .show(ui, |ui| {
                let bar_rect = ui.max_rect();
                let top = bar_rect.top();
                let bottom = bar_rect.bottom();

                let close_rect = Rect::from_min_max(
                    Pos2::new(
                        (bar_rect.right() - CLOSE_BUTTON_WIDTH).max(bar_rect.left()),
                        top,
                    ),
                    Pos2::new(bar_rect.right(), bottom),
                );
                let max_rect = Rect::from_min_max(
                    Pos2::new(
                        (close_rect.left() - MAXIMIZE_BUTTON_WIDTH).max(bar_rect.left()),
                        top,
                    ),
                    Pos2::new(close_rect.left(), bottom),
                );
                let min_rect = Rect::from_min_max(
                    Pos2::new(
                        (max_rect.left() - MINIMIZE_BUTTON_WIDTH).max(bar_rect.left()),
                        top,
                    ),
                    Pos2::new(max_rect.left(), bottom),
                );
                let drag_rect = Rect::from_min_max(
                    Pos2::new(bar_rect.left(), top),
                    Pos2::new(min_rect.left(), bottom),
                );

                if !deterministic && drag_rect.width() > 0.0 {
                    attach_window_drag_area(
                        ui,
                        drag_rect,
                        ui.make_persistent_id("nyxia_window_chrome_drag"),
                    );
                }

                if paint_window_control(
                    ui,
                    min_rect,
                    WindowControlKind::Minimize,
                    is_maximized,
                    palette,
                    deterministic,
                )
                .clicked()
                    && !deterministic
                {
                    ui.ctx().send_viewport_cmd(ViewportCommand::Minimized(true));
                }

                if paint_window_control(
                    ui,
                    max_rect,
                    WindowControlKind::MaximizeRestore,
                    is_maximized,
                    palette,
                    deterministic,
                )
                .clicked()
                    && !deterministic
                {
                    ui.ctx()
                        .send_viewport_cmd(ViewportCommand::Maximized(!is_maximized));
                }

                if paint_window_control(
                    ui,
                    close_rect,
                    WindowControlKind::Close,
                    is_maximized,
                    palette,
                    deterministic,
                )
                .clicked()
                    && !deterministic
                {
                    ui.ctx().send_viewport_cmd(ViewportCommand::Close);
                }
            });
    }

    /// Render the live-only 8-way borderless resize handles, synchronize Windows 11 DWM
    /// rounded corners/border color, and paint the `1px` fallback outer border when needed.
    pub(super) fn render_window_chrome_overlay(
        &mut self,
        ctx: &egui::Context,
        palette: &ThemePalette,
    ) {
        if self.deterministic {
            return;
        }

        let is_maximized = is_viewport_maximized(ctx);
        self.window_chrome.sync_native_chrome(is_maximized, palette);

        if is_maximized {
            return;
        }

        let viewport = ctx.content_rect();
        if viewport.width() < RESIZE_CORNER_SIZE * 2.0 + 2.0
            || viewport.height() < RESIZE_CORNER_SIZE * 2.0 + 2.0
        {
            return;
        }

        if !self.window_chrome.dwm_rounded_active() {
            let border_painter = ctx.layer_painter(LayerId::new(
                Order::Foreground,
                Id::unique("nyxia_window_chrome_outer_border"),
            ));
            border_painter.rect_stroke(
                viewport,
                CornerRadius::ZERO,
                Stroke::new(1.0, palette.border_subtle),
                StrokeKind::Inside,
            );
        }

        for (idx, (dir, handle_rect)) in resize_handle_rects(viewport).into_iter().enumerate() {
            if handle_rect.width() <= 0.0 || handle_rect.height() <= 0.0 {
                continue;
            }
            egui::Area::new(Id::unique(("nyxia_resize_handle", idx)))
                .fixed_pos(handle_rect.min)
                .order(Order::Foreground)
                .interactable(true)
                .show(ctx, |ui| {
                    let (_, resp) =
                        ui.allocate_exact_size(handle_rect.size(), Sense::click_and_drag());
                    let resp = resp.on_hover_cursor(resize_cursor_icon(dir));
                    let primary_pressed = ctx.input(|i| i.pointer.primary_pressed());
                    if resp.is_pointer_button_down_on() && primary_pressed {
                        ctx.send_viewport_cmd(ViewportCommand::BeginResize(dir));
                    }
                });
        }
    }
}

fn paint_window_control(
    ui: &mut Ui,
    rect: Rect,
    kind: WindowControlKind,
    is_maximized: bool,
    palette: &ThemePalette,
    deterministic: bool,
) -> Response {
    let id_salt = match kind {
        WindowControlKind::Minimize => "nyxia_chrome_minimize",
        WindowControlKind::MaximizeRestore => "nyxia_chrome_maximize",
        WindowControlKind::Close => "nyxia_chrome_close",
    };
    let resp = ui.interact(rect, ui.make_persistent_id(id_salt), Sense::click());

    if ui.is_rect_visible(rect) {
        let hovered = !deterministic && resp.hovered();
        let pressed = !deterministic && resp.is_pointer_button_down_on();
        let t = if deterministic {
            0.0
        } else {
            ui.ctx().animate_bool_with_time(resp.id, hovered, 0.12)
        };

        let (fill, glyph_color) = match kind {
            WindowControlKind::Close => {
                let bg = if pressed {
                    CLOSE_PRESSED_FILL
                } else {
                    Color32::TRANSPARENT.lerp_to_gamma(CLOSE_HOVER_FILL, t)
                };
                let fg = if pressed {
                    Color32::WHITE
                } else {
                    palette.text_muted.lerp_to_gamma(Color32::WHITE, t)
                };
                (bg, fg)
            }
            WindowControlKind::Minimize | WindowControlKind::MaximizeRestore => {
                let bg = if pressed {
                    palette.bg_hover.lerp_to_gamma(palette.bg_inset, 0.35)
                } else {
                    Color32::TRANSPARENT.lerp_to_gamma(palette.bg_hover, t)
                };
                let fg = palette.text_muted.lerp_to_gamma(palette.text_primary, t);
                (bg, fg)
            }
        };

        let painter = ui.painter();
        if fill != Color32::TRANSPARENT {
            painter.rect_filled(rect, CornerRadius::ZERO, fill);
        }
        paint_control_glyph(painter, rect, kind, is_maximized, glyph_color);
    }

    if deterministic {
        resp
    } else {
        let tip = match kind {
            WindowControlKind::Minimize => "Minimize",
            WindowControlKind::MaximizeRestore => {
                if is_maximized {
                    "Restore"
                } else {
                    "Maximize"
                }
            }
            WindowControlKind::Close => "Close",
        };
        resp.on_hover_text(tip)
    }
}

fn paint_control_glyph(
    painter: &Painter,
    rect: Rect,
    kind: WindowControlKind,
    is_maximized: bool,
    color: Color32,
) {
    let cx = rect.center().x.round();
    let cy = rect.center().y.round();
    let stroke = Stroke::new(1.25, color);

    match kind {
        WindowControlKind::Minimize => {
            let y = cy + 0.5;
            painter.line_segment([Pos2::new(cx - 5.0, y), Pos2::new(cx + 5.0, y)], stroke);
        }
        WindowControlKind::MaximizeRestore => {
            if is_maximized {
                // Clean overlapping double-square restore icon (exact 9×9 outer footprint).
                let front = Rect::from_min_size(Pos2::new(cx - 4.5, cy - 2.5), Vec2::splat(7.0));
                painter.rect_stroke(front, CornerRadius::ZERO, stroke, StrokeKind::Middle);
                let back_outline = vec![
                    Pos2::new(cx - 2.5, cy - 2.5),
                    Pos2::new(cx - 2.5, cy - 4.5),
                    Pos2::new(cx + 4.5, cy - 4.5),
                    Pos2::new(cx + 4.5, cy + 2.5),
                    Pos2::new(cx + 2.5, cy + 2.5),
                ];
                painter.add(Shape::line(back_outline, stroke));
            } else {
                // Centered 9×9px stroked square snapped to pixel centers.
                let sq = Rect::from_center_size(Pos2::new(cx, cy), Vec2::splat(9.0));
                painter.rect_stroke(sq, CornerRadius::ZERO, stroke, StrokeKind::Middle);
            }
        }
        WindowControlKind::Close => {
            let half = 4.5;
            painter.line_segment(
                [
                    Pos2::new(cx - half, cy - half),
                    Pos2::new(cx + half, cy + half),
                ],
                stroke,
            );
            painter.line_segment(
                [
                    Pos2::new(cx + half, cy - half),
                    Pos2::new(cx - half, cy + half),
                ],
                stroke,
            );
        }
    }
}

#[cfg(windows)]
mod win32_dwm {
    use std::ffi::c_void;

    use egui::Color32;

    use super::colorref_from_color32;

    type Hwnd = *mut c_void;
    type Lparam = isize;

    const DWMWA_WINDOW_CORNER_PREFERENCE: u32 = 33;
    const DWMWA_BORDER_COLOR: u32 = 34;
    const DWMWCP_DONOTROUND: u32 = 1;
    const DWMWCP_ROUND: u32 = 2;
    const DWMWA_COLOR_DEFAULT: u32 = 0xFFFF_FFFF;

    const LAUNCHER_TITLE_UTF16: [u16; 5] = [
        b'N' as u16,
        b'y' as u16,
        b'x' as u16,
        b'i' as u16,
        b'a' as u16,
    ];

    #[link(name = "dwmapi")]
    unsafe extern "system" {
        fn DwmSetWindowAttribute(
            hwnd: Hwnd,
            dw_attribute: u32,
            pv_attribute: *const c_void,
            cb_attribute: u32,
        ) -> i32;
    }

    #[link(name = "user32")]
    unsafe extern "system" {
        fn EnumThreadWindows(
            dw_thread_id: u32,
            lpfn: unsafe extern "system" fn(Hwnd, Lparam) -> i32,
            l_param: Lparam,
        ) -> i32;
        fn IsWindow(hwnd: Hwnd) -> i32;
        fn IsWindowVisible(hwnd: Hwnd) -> i32;
        fn GetWindowTextW(hwnd: Hwnd, lp_string: *mut u16, n_max_count: i32) -> i32;
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentThreadId() -> u32;
    }

    struct EnumLauncherState {
        found: Hwnd,
    }

    unsafe extern "system" fn enum_find_launcher_hwnd(hwnd: Hwnd, lparam: Lparam) -> i32 {
        // SAFETY: `lparam` points to the live stack-allocated `EnumLauncherState` during
        // synchronous `EnumThreadWindows` enumeration.
        let state = unsafe { &mut *(lparam as *mut EnumLauncherState) };
        // SAFETY: `hwnd` is a valid top-level window handle provided by `EnumThreadWindows`.
        if unsafe { IsWindowVisible(hwnd) } == 0 {
            return 1;
        }
        let mut buf = [0u16; 64];
        // SAFETY: `buf` is a valid writable UTF-16 buffer of length 64.
        let len = unsafe { GetWindowTextW(hwnd, buf.as_mut_ptr(), buf.len() as i32) };
        if len > 0 && buf[..len as usize] == LAUNCHER_TITLE_UTF16 {
            state.found = hwnd;
            return 0;
        }
        1
    }

    /// Locate the visible launcher window handle owned by the current UI thread.
    #[must_use]
    pub(super) fn find_launcher_hwnd() -> Option<usize> {
        // SAFETY: `GetCurrentThreadId` has no preconditions.
        let tid = unsafe { GetCurrentThreadId() };
        let mut state = EnumLauncherState {
            found: std::ptr::null_mut(),
        };
        // SAFETY: `state` remains live on the stack for the entire synchronous enumeration.
        unsafe {
            let _ = EnumThreadWindows(
                tid,
                enum_find_launcher_hwnd,
                (&mut state as *mut EnumLauncherState) as Lparam,
            );
        }
        if state.found.is_null() {
            None
        } else {
            Some(state.found as usize)
        }
    }

    /// Check whether a cached `HWND` still refers to a live window.
    #[must_use]
    pub(super) fn is_valid_window(hwnd: usize) -> bool {
        // SAFETY: `IsWindow` safely validates any arbitrary window handle value.
        unsafe { IsWindow(hwnd as Hwnd) != 0 }
    }

    /// Apply Windows 11 DWM rounded corners and theme-matched border color to `hwnd`.
    ///
    /// Returns `true` when both `DWMWA_WINDOW_CORNER_PREFERENCE` and `DWMWA_BORDER_COLOR`
    /// succeeded (Windows 11+), or `false` so the caller paints a crisp `1px` fallback stroke.
    #[must_use]
    pub(super) fn apply_dwm_chrome(
        hwnd: usize,
        is_maximized: bool,
        border_subtle: Color32,
    ) -> bool {
        let hwnd = hwnd as Hwnd;
        let corner_pref: u32 = if is_maximized {
            DWMWCP_DONOTROUND
        } else {
            DWMWCP_ROUND
        };
        // SAFETY: `hwnd` is the current thread's launcher window and `corner_pref` is a valid `u32`.
        let hr_corner = unsafe {
            DwmSetWindowAttribute(
                hwnd,
                DWMWA_WINDOW_CORNER_PREFERENCE,
                (&corner_pref as *const u32).cast::<c_void>(),
                std::mem::size_of::<u32>() as u32,
            )
        };

        let border_color: u32 = if is_maximized {
            DWMWA_COLOR_DEFAULT
        } else {
            colorref_from_color32(border_subtle)
        };
        // SAFETY: `hwnd` is the current thread's launcher window and `border_color` is a valid `u32`.
        let hr_border = unsafe {
            DwmSetWindowAttribute(
                hwnd,
                DWMWA_BORDER_COLOR,
                (&border_color as *const u32).cast::<c_void>(),
                std::mem::size_of::<u32>() as u32,
            )
        };

        hr_corner >= 0 && hr_border >= 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::headless_png::{SHOWCASE_HEIGHT, SHOWCASE_WIDTH, render_showcase_rgba};
    use crate::ui::Tab;

    #[test]
    fn colorref_from_color32_packs_bgr_byte_layout() {
        assert_eq!(
            colorref_from_color32(Color32::from_rgb(0x12, 0x34, 0x56)),
            0x0056_3412
        );
        assert_eq!(
            colorref_from_color32(Color32::from_rgb(255, 0, 0)),
            0x0000_00FF
        );
        assert_eq!(
            colorref_from_color32(Color32::from_rgb(0, 255, 0)),
            0x0000_FF00
        );
        assert_eq!(
            colorref_from_color32(Color32::from_rgb(0, 0, 255)),
            0x00FF_0000
        );
        assert_eq!(
            colorref_from_color32(ThemeId::EmeraldDark.palette().border_subtle),
            (42u32) | (48u32 << 8) | (57u32 << 16)
        );
    }

    #[test]
    fn resolve_resize_direction_covers_handles_and_protects_window_buttons() {
        let vp = Rect::from_min_size(Pos2::ZERO, Vec2::new(1120.0, 680.0));

        // Non-button corners
        assert_eq!(
            resolve_resize_direction(Pos2::new(2.0, 2.0), vp, false),
            Some(ResizeDirection::NorthWest)
        );
        assert_eq!(
            resolve_resize_direction(Pos2::new(6.0, 6.0), vp, false),
            Some(ResizeDirection::NorthWest)
        );
        assert_eq!(
            resolve_resize_direction(Pos2::new(2.0, 678.0), vp, false),
            Some(ResizeDirection::SouthWest)
        );
        assert_eq!(
            resolve_resize_direction(Pos2::new(1118.0, 678.0), vp, false),
            Some(ResizeDirection::SouthEast)
        );

        // All 4 edges outside the top-right 118×30px window button cluster
        assert_eq!(
            resolve_resize_direction(Pos2::new(560.0, 2.0), vp, false),
            Some(ResizeDirection::North)
        );
        assert_eq!(
            resolve_resize_direction(Pos2::new(1000.0, 2.0), vp, false),
            Some(ResizeDirection::North)
        );
        assert_eq!(
            resolve_resize_direction(Pos2::new(560.0, 678.0), vp, false),
            Some(ResizeDirection::South)
        );
        assert_eq!(
            resolve_resize_direction(Pos2::new(2.0, 340.0), vp, false),
            Some(ResizeDirection::West)
        );
        assert_eq!(
            resolve_resize_direction(Pos2::new(1118.0, 31.0), vp, false),
            Some(ResizeDirection::East)
        );
        assert_eq!(
            resolve_resize_direction(Pos2::new(1118.0, 340.0), vp, false),
            Some(ResizeDirection::East)
        );

        // Zero overlap across the entire top-right 118×30px Minimize / Maximize / Close cluster
        // (including top 4px rows of every button, right 4px column of Close, and extreme corner).
        let controls_left = 1120.0 - WINDOW_CONTROLS_WIDTH;
        for sample in [
            Pos2::new(controls_left, 0.0),        // Minimize exact top-left corner
            Pos2::new(controls_left + 1.0, 1.0),  // Minimize top edge
            Pos2::new(controls_left + 19.0, 2.0), // Minimize top center
            Pos2::new(controls_left + 57.0, 1.0), // Maximize top edge
            Pos2::new(controls_left + 95.0, 2.0), // Close top edge
            Pos2::new(1119.0, 0.5),               // Close extreme top-right corner
            Pos2::new(1119.0, 2.0),               // Close upper-right fringe
            Pos2::new(1118.0, 15.0),              // Close mid-right fringe
            Pos2::new(1118.0, CHROME_BAR_HEIGHT), // Close exact bottom-right edge
            Pos2::new(1099.0, 15.0),              // Close center
            Pos2::new(560.0, 340.0),              // Window interior
            Pos2::new(-1.0, 10.0),                // Outside viewport
        ] {
            assert_eq!(
                resolve_resize_direction(sample, vp, false),
                None,
                "window button / interior point {sample:?} must not trigger resize"
            );
        }

        // Maximized disables every single handle
        for sample in [
            Pos2::new(1.0, 1.0),
            Pos2::new(1119.0, 1.0),
            Pos2::new(1.0, 679.0),
            Pos2::new(1119.0, 679.0),
            Pos2::new(560.0, 1.0),
            Pos2::new(560.0, 679.0),
            Pos2::new(1.0, 340.0),
            Pos2::new(1119.0, 340.0),
        ] {
            assert_eq!(
                resolve_resize_direction(sample, vp, true),
                None,
                "maximized viewport must disable resize at {sample:?}"
            );
        }
    }

    #[test]
    fn deterministic_chrome_preserves_theme_invariants_and_draws_controls() {
        // Non-emerald themes must render zero green/emerald leak pixels even with window controls.
        for theme_id in [ThemeId::AmberDark, ThemeId::BlueDark, ThemeId::MonoDark] {
            for tab in [Tab::Library, Tab::Packer] {
                let rgba = render_showcase_rgba(tab, theme_id, SHOWCASE_WIDTH, SHOWCASE_HEIGHT);
                let leaked = rgba
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .filter(|px| {
                        px[1] > px[0].saturating_add(25)
                            && px[1] > px[2].saturating_add(15)
                            && px[1] > 90
                    })
                    .count();
                assert_eq!(
                    leaked, 0,
                    "{tab:?}/{theme_id:?} rendered {leaked} unexpected green pixels"
                );
            }
        }

        // Emerald dark and light views must retain emerald accents, luma bounds, and visible
        // procedural window control glyphs in the top-right 118×30px chrome strip.
        for (tab, theme_id) in [
            (Tab::Library, ThemeId::EmeraldDark),
            (Tab::Library, ThemeId::EmeraldLight),
            (Tab::Packer, ThemeId::EmeraldDark),
            (Tab::Settings, ThemeId::EmeraldDark),
        ] {
            let rgba = render_showcase_rgba(tab, theme_id, SHOWCASE_WIDTH, SHOWCASE_HEIGHT);
            let bg = theme_id.palette().bg_canvas.to_array();
            let mut emerald_pixels = 0usize;
            let mut luma_sum = 0u64;
            for px in rgba.as_chunks::<4>().0 {
                if px[1] > px[0].saturating_add(25) && px[1] > 90 {
                    emerald_pixels += 1;
                }
                luma_sum += (u64::from(px[0]) + u64::from(px[1]) + u64::from(px[2])) / 3;
            }
            let mean_luma = luma_sum as f64 / (SHOWCASE_WIDTH * SHOWCASE_HEIGHT) as f64;
            if theme_id.is_dark() {
                assert!(
                    mean_luma < 80.0,
                    "{tab:?} dark mean_luma too high: {mean_luma:.1}"
                );
            } else {
                assert!(
                    mean_luma > 180.0,
                    "{tab:?} light mean_luma too low: {mean_luma:.1}"
                );
            }
            assert!(
                emerald_pixels > 1_500,
                "{tab:?}/{theme_id:?} emerald_pixels too low: {emerald_pixels}"
            );

            let mut control_pixels = 0usize;
            for y in 0..(CHROME_BAR_HEIGHT as usize) {
                for x in (SHOWCASE_WIDTH - 118)..SHOWCASE_WIDTH {
                    let off = (y * SHOWCASE_WIDTH + x) * 4;
                    if rgba[off..off + 4] != bg {
                        control_pixels += 1;
                    }
                }
            }
            assert!(
                control_pixels >= 40,
                "{tab:?}/{theme_id:?} expected visible top-right chrome glyphs, got {control_pixels} px"
            );
        }
    }
}
