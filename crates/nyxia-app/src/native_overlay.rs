//! Pure-Rust software RGBA8 subrect rasterizer for GPU-composited non-interactive overlays
//! (`F3` performance HUD and calm shader compilation pill) presented directly on the native
//! Vulkan swapchain without CPU readback.

use std::sync::Arc;
use std::time::{Duration, Instant};

use egui::Color32;
use nyxia_d3d12::NativeOverlayLayer;

use crate::game_window::CompilationPillState;
use crate::overlay::{
    compilation_pill_detail_lines, format_elapsed_mm_ss, format_pill_rate_suffix,
    indeterminate_sweep_span,
};
use crate::perf_hud::{
    FrameTimeHistory, PerfHudFormattedContent, PerfHudSnapshot, PerfHudValueTone, PerfOverlayLevel,
    format_perf_hud_content,
};
use crate::theme::ThemePalette;

/// Base bitmap glyph width in unscaled pixels.
const GLYPH_W: u32 = 5;
/// Base bitmap glyph height in unscaled pixels (rows `0..=6` cap/x-height/baseline, row `7` descender).
const GLYPH_H: u32 = 8;
/// Horizontal character advance in unscaled pixels (`5px glyph + 1px gap`).
const GLYPH_ADVANCE: u32 = 6;
/// Minimum interval between steady-state HUD re-rasterizations when only telemetry ticks.
const HUD_UPDATE_INTERVAL: Duration = Duration::from_millis(100);
/// Minimum interval between compilation pill animation/fade ticks (~20 Hz).
const PILL_UPDATE_INTERVAL: Duration = Duration::from_millis(50);
/// Minimum elapsed guest `Present` stall duration before the compilation pill shifts into calm
/// warm-amber stall feedback (`MM:SS` elapsed clock + reassurance sub-line).
pub(crate) const COMPILATION_PILL_STALL_FEEDBACK_THRESHOLD: Duration = Duration::from_secs(3);
/// Shared headline displayed by both the native GPU and egui fallback compilation pills.
pub(crate) const COMPILATION_PILL_HEADLINE: &str = "Compiling shaders…";
/// Shared stall reassurance sub-line displayed by both compilation pill renderers.
pub(crate) const COMPILATION_PILL_STALL_NOTE: &str = "Large shader in progress…";
/// Shared card fill RGBA8 used by both compilation pill renderers.
pub(crate) const COMPILATION_PILL_FILL_RGBA: [u8; 4] = [13, 15, 19, 230];
/// Shared hairline card border RGBA8 used by both compilation pill renderers.
pub(crate) const COMPILATION_PILL_BORDER_RGBA: [u8; 4] = [255, 255, 255, 32];
/// Shared detail counter text RGBA8 used by both compilation pill renderers.
pub(crate) const COMPILATION_PILL_DETAIL_RGBA: [u8; 4] = [154, 166, 184, 255];
/// Shared stall reassurance text RGBA8 used by both compilation pill renderers.
pub(crate) const COMPILATION_PILL_STALL_NOTE_RGBA: [u8; 4] = [218, 192, 148, 255];
/// Shared bottom shimmer track RGBA8 used by both compilation pill renderers.
pub(crate) const COMPILATION_PILL_BAR_TRACK_RGBA: [u8; 4] = [255, 255, 255, 20];
/// Calm Concept B warm amber used for stall feedback and warning telemetry values.
pub(crate) const AMBER_WARN: [u8; 4] = [245, 158, 11, 255];

/// Compute an integer physical-pixel UI scale factor from the swapchain's physical pixel extent.
#[must_use]
pub fn overlay_pixel_scale(surface_w: u32, surface_h: u32) -> u32 {
    let min_dim = surface_w.min(surface_h);
    if min_dim >= 1800 {
        3
    } else if min_dim >= 640 {
        2
    } else {
        1
    }
}

/// Look up the clean-room 5x8 bitmap (5 LSBs per row, MSB = leftmost pixel) for `ch`.
///
/// Rows `0..=6` hold cap height, x-height (rows `2..=6`), and baseline (row `6`), while row `7`
/// holds lowercase descenders (`g`, `j`, `p`, `q`, `y`). Covers all printable ASCII
/// (`0x20..=0x7E`, including `/` and `~`) plus Unicode punctuation used by the F3 HUD and shader
/// compilation pill (`·`, `—`, `…`, `•`). Returns `None` only for unmapped codepoints so tests
/// can verify zero missing-glyph boxes across all formatted strings.
#[must_use]
pub(crate) fn glyph_bitmap(ch: char) -> Option<[u8; 8]> {
    let rows = match ch {
        ' ' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
        '!' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04, 0x00],
        '"' => [0x0A, 0x0A, 0x0A, 0x00, 0x00, 0x00, 0x00, 0x00],
        '#' => [0x0A, 0x1F, 0x0A, 0x0A, 0x1F, 0x0A, 0x00, 0x00],
        '$' => [0x04, 0x0F, 0x14, 0x0E, 0x05, 0x1E, 0x04, 0x00],
        '%' => [0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03, 0x00],
        '&' => [0x0C, 0x12, 0x14, 0x08, 0x15, 0x12, 0x0D, 0x00],
        '\'' => [0x04, 0x04, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00],
        '(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02, 0x00],
        ')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08, 0x00],
        '*' => [0x00, 0x0A, 0x04, 0x1F, 0x04, 0x0A, 0x00, 0x00],
        '+' => [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00, 0x00],
        ',' => [0x00, 0x00, 0x00, 0x00, 0x04, 0x04, 0x08, 0x00],
        '-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00, 0x00],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C, 0x00],
        '/' => [0x01, 0x01, 0x02, 0x04, 0x08, 0x10, 0x10, 0x00],
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E, 0x00],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E, 0x00],
        '2' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F, 0x00],
        '3' => [0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E, 0x00],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02, 0x00],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E, 0x00],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E, 0x00],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08, 0x00],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E, 0x00],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C, 0x00],
        ':' => [0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00, 0x00],
        ';' => [0x00, 0x0C, 0x0C, 0x00, 0x04, 0x04, 0x08, 0x00],
        '<' => [0x02, 0x04, 0x08, 0x10, 0x08, 0x04, 0x02, 0x00],
        '=' => [0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00, 0x00],
        '>' => [0x08, 0x04, 0x02, 0x01, 0x02, 0x04, 0x08, 0x00],
        '?' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x00, 0x04, 0x00],
        '@' => [0x0E, 0x11, 0x17, 0x15, 0x17, 0x10, 0x0E, 0x00],
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11, 0x00],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E, 0x00],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E, 0x00],
        'D' => [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C, 0x00],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F, 0x00],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10, 0x00],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F, 0x00],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11, 0x00],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E, 0x00],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C, 0x00],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11, 0x00],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F, 0x00],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11, 0x00],
        'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11, 0x00],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E, 0x00],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10, 0x00],
        'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D, 0x00],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11, 0x00],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E, 0x00],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x00],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E, 0x00],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04, 0x00],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11, 0x00],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11, 0x00],
        'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04, 0x00],
        'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F, 0x00],
        '[' => [0x0E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0E, 0x00],
        '\\' => [0x10, 0x10, 0x08, 0x04, 0x02, 0x01, 0x01, 0x00],
        ']' => [0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E, 0x00],
        '^' => [0x04, 0x0A, 0x11, 0x00, 0x00, 0x00, 0x00, 0x00],
        '_' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F, 0x00],
        '`' => [0x08, 0x04, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00],
        'a' => [0x00, 0x00, 0x0E, 0x01, 0x0F, 0x11, 0x0F, 0x00],
        'b' => [0x10, 0x10, 0x1E, 0x11, 0x11, 0x11, 0x1E, 0x00],
        'c' => [0x00, 0x00, 0x0E, 0x10, 0x10, 0x11, 0x0E, 0x00],
        'd' => [0x01, 0x01, 0x0F, 0x11, 0x11, 0x11, 0x0F, 0x00],
        'e' => [0x00, 0x00, 0x0E, 0x11, 0x1F, 0x10, 0x0E, 0x00],
        'f' => [0x06, 0x08, 0x1E, 0x08, 0x08, 0x08, 0x08, 0x00],
        'g' => [0x00, 0x00, 0x0F, 0x11, 0x11, 0x0F, 0x01, 0x0E],
        'h' => [0x10, 0x10, 0x1E, 0x11, 0x11, 0x11, 0x11, 0x00],
        'i' => [0x04, 0x00, 0x0C, 0x04, 0x04, 0x04, 0x0E, 0x00],
        'j' => [0x02, 0x00, 0x06, 0x02, 0x02, 0x02, 0x12, 0x0C],
        'k' => [0x10, 0x10, 0x12, 0x14, 0x18, 0x14, 0x12, 0x00],
        'l' => [0x0C, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E, 0x00],
        'm' => [0x00, 0x00, 0x1A, 0x15, 0x15, 0x15, 0x11, 0x00],
        'n' => [0x00, 0x00, 0x1E, 0x11, 0x11, 0x11, 0x11, 0x00],
        'o' => [0x00, 0x00, 0x0E, 0x11, 0x11, 0x11, 0x0E, 0x00],
        'p' => [0x00, 0x00, 0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10],
        'q' => [0x00, 0x00, 0x0F, 0x11, 0x11, 0x0F, 0x01, 0x01],
        'r' => [0x00, 0x00, 0x16, 0x19, 0x10, 0x10, 0x10, 0x00],
        's' => [0x00, 0x00, 0x0F, 0x10, 0x0E, 0x01, 0x1E, 0x00],
        't' => [0x08, 0x08, 0x1E, 0x08, 0x08, 0x09, 0x06, 0x00],
        'u' => [0x00, 0x00, 0x11, 0x11, 0x11, 0x13, 0x0D, 0x00],
        'v' => [0x00, 0x00, 0x11, 0x11, 0x11, 0x0A, 0x04, 0x00],
        'w' => [0x00, 0x00, 0x11, 0x11, 0x15, 0x15, 0x0A, 0x00],
        'x' => [0x00, 0x00, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x00],
        'y' => [0x00, 0x00, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        'z' => [0x00, 0x00, 0x1F, 0x02, 0x04, 0x08, 0x1F, 0x00],
        '{' => [0x02, 0x04, 0x04, 0x08, 0x04, 0x04, 0x02, 0x00],
        '|' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x00],
        '}' => [0x08, 0x04, 0x04, 0x02, 0x04, 0x04, 0x08, 0x00],
        '~' => [0x00, 0x00, 0x08, 0x15, 0x02, 0x00, 0x00, 0x00],
        // Middle dot '·' (U+00B7)
        '·' => [0x00, 0x00, 0x0C, 0x0C, 0x00, 0x00, 0x00, 0x00],
        // Em dash '—' (U+2014)
        '—' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00, 0x00],
        // Horizontal ellipsis '…' (U+2026)
        '…' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x15, 0x15, 0x00],
        // Bullet '•' (U+2022)
        '•' => [0x00, 0x00, 0x0E, 0x0E, 0x0E, 0x00, 0x00, 0x00],
        _ => return None,
    };
    Some(rows)
}

#[inline]
fn rgb_a(color: Color32, alpha: u8) -> [u8; 4] {
    [color.r(), color.g(), color.b(), alpha]
}

#[inline]
fn with_scaled_alpha(color: [u8; 4], coverage: f32) -> [u8; 4] {
    [
        color[0],
        color[1],
        color[2],
        ((color[3] as f32) * coverage.clamp(0.0, 1.0))
            .round()
            .clamp(0.0, 255.0) as u8,
    ]
}

/// Exact Euclidean signed distance from point `(px, py)` to an axis-aligned rounded box centered
/// at `(cx, cy)` with half-extents `(half_w, half_h)` and corner `radius`.
///
/// Negative inside, `0.0` on the boundary, positive outside.
#[inline]
fn sdf_rounded_box(
    px: f32,
    py: f32,
    cx: f32,
    cy: f32,
    half_w: f32,
    half_h: f32,
    radius: f32,
) -> f32 {
    let r = radius.clamp(0.0, half_w.min(half_h).max(0.0));
    let qx = (px - cx).abs() - (half_w - r);
    let qy = (py - cy).abs() - (half_h - r);
    let outside = qx.max(0.0).hypot(qy.max(0.0));
    let inside = qx.max(qy).min(0.0);
    outside + inside - r
}

/// Exact Euclidean distance from point `(px, py)` to line segment `(ax, ay)-(bx, by)`.
#[inline]
fn sdf_segment(px: f32, py: f32, ax: f32, ay: f32, bx: f32, by: f32) -> f32 {
    let pax = px - ax;
    let pay = py - ay;
    let bax = bx - ax;
    let bay = by - ay;
    let denom = bax * bax + bay * bay;
    let h = if denom > 1e-6 {
        ((pax * bax + pay * bay) / denom).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (pax - bax * h).hypot(pay - bay * h)
}

#[inline]
fn blend_straight_over(dst: [u8; 4], src: [u8; 4]) -> [u8; 4] {
    let sa = src[3] as f32 / 255.0;
    if sa <= 0.0 {
        return dst;
    }
    if sa >= 1.0 {
        return src;
    }
    let da = dst[3] as f32 / 255.0;
    let out_a = sa + da * (1.0 - sa);
    if out_a <= 0.0 {
        return [0, 0, 0, 0];
    }
    let blend = |sc: u8, dc: u8| -> u8 {
        let premul = (sc as f32) * sa + (dc as f32) * da * (1.0 - sa);
        (premul / out_a).round().clamp(0.0, 255.0) as u8
    };
    [
        blend(src[0], dst[0]),
        blend(src[1], dst[1]),
        blend(src[2], dst[2]),
        (out_a * 255.0).round().clamp(0.0, 255.0) as u8,
    ]
}

/// Straight-alpha RGBA8 software canvas used to rasterize one overlay card subrect.
struct RgbaCanvas {
    width: u32,
    height: u32,
    pixels: Vec<u8>,
}

impl RgbaCanvas {
    fn new(width: u32, height: u32) -> Self {
        let len = (width as usize)
            .saturating_mul(height as usize)
            .saturating_mul(4);
        Self {
            width,
            height,
            pixels: vec![0u8; len],
        }
    }

    #[inline]
    fn blend_pixel(&mut self, x: i32, y: i32, color: [u8; 4]) {
        if x < 0 || y < 0 || x >= self.width as i32 || y >= self.height as i32 || color[3] == 0 {
            return;
        }
        let idx = ((y as u32 * self.width + x as u32) * 4) as usize;
        let dst = [
            self.pixels[idx],
            self.pixels[idx + 1],
            self.pixels[idx + 2],
            self.pixels[idx + 3],
        ];
        let out = blend_straight_over(dst, color);
        self.pixels[idx..idx + 4].copy_from_slice(&out);
    }

    fn fill_rect(&mut self, x: i32, y: i32, w: i32, h: i32, color: [u8; 4]) {
        if w <= 0 || h <= 0 || color[3] == 0 {
            return;
        }
        let x0 = x.max(0);
        let y0 = y.max(0);
        let x1 = (x + w).min(self.width as i32);
        let y1 = (y + h).min(self.height as i32);
        for py in y0..y1 {
            for px in x0..x1 {
                self.blend_pixel(px, py, color);
            }
        }
    }

    /// Fill the entire canvas with an analytically SDF-antialiased rounded card and uniform
    /// inset border ring. Translucent hairline borders are composited over `fill` so the perimeter
    /// retains full card opacity with a crisp luminous rim.
    fn fill_rounded_card(&mut self, radius: u32, border_px: u32, fill: [u8; 4], border: [u8; 4]) {
        let w = self.width as i32;
        let h = self.height as i32;
        if w <= 0 || h <= 0 {
            return;
        }
        let half_w = self.width as f32 * 0.5;
        let half_h = self.height as f32 * 0.5;
        let r = (radius as f32).min(half_w).min(half_h).max(0.0);
        let bw = (border_px as f32).max(0.0);
        let ring = blend_straight_over(fill, border);

        let fa = fill[3] as f32 / 255.0;
        let ra = ring[3] as f32 / 255.0;

        for py in 0..h {
            let cy_p = py as f32 + 0.5;
            for px in 0..w {
                let cx_p = px as f32 + 0.5;
                let d = sdf_rounded_box(cx_p, cy_p, half_w, half_h, half_w, half_h, r);
                let cov_out = (0.5 - d).clamp(0.0, 1.0);
                if cov_out <= 0.0 {
                    continue;
                }
                let cov_in = (0.5 - (d + bw)).clamp(0.0, 1.0);
                let w_in = cov_in;
                let w_ring = (cov_out - cov_in).max(0.0);
                let out_a = fa * w_in + ra * w_ring;
                if out_a <= 0.0 {
                    continue;
                }
                let mix = |fc: u8, rc: u8| -> u8 {
                    let premul = (fc as f32) * fa * w_in + (rc as f32) * ra * w_ring;
                    (premul / out_a).round().clamp(0.0, 255.0) as u8
                };
                let color = [
                    mix(fill[0], ring[0]),
                    mix(fill[1], ring[1]),
                    mix(fill[2], ring[2]),
                    (out_a * 255.0).round().clamp(0.0, 255.0) as u8,
                ];
                let idx = ((py as u32 * self.width + px as u32) * 4) as usize;
                self.pixels[idx..idx + 4].copy_from_slice(&color);
            }
        }
    }

    /// Fill a rounded rectangle with smooth analytical SDF corner antialiasing.
    fn fill_rounded_rect(&mut self, x: i32, y: i32, w: i32, h: i32, radius: i32, color: [u8; 4]) {
        if w <= 0 || h <= 0 || color[3] == 0 {
            return;
        }
        let half_w = w as f32 * 0.5;
        let half_h = h as f32 * 0.5;
        let cx = x as f32 + half_w;
        let cy = y as f32 + half_h;
        let r = (radius.max(0) as f32).min(half_w).min(half_h);

        let x0 = x.max(0);
        let y0 = y.max(0);
        let x1 = (x + w).min(self.width as i32);
        let y1 = (y + h).min(self.height as i32);
        for py in y0..y1 {
            let fy = py as f32 + 0.5;
            for px in x0..x1 {
                let d = sdf_rounded_box(px as f32 + 0.5, fy, cx, cy, half_w, half_h, r);
                let cov = (0.5 - d).clamp(0.0, 1.0);
                if cov > 0.0 {
                    self.blend_pixel(px, py, with_scaled_alpha(color, cov));
                }
            }
        }
    }

    /// Stroke an inset rounded rectangle perimeter with smooth analytical SDF antialiasing.
    fn stroke_rounded_rect(
        &mut self,
        x: i32,
        y: i32,
        w: i32,
        h: i32,
        radius: f32,
        border_px: f32,
        color: [u8; 4],
    ) {
        if w <= 0 || h <= 0 || border_px <= 0.0 || color[3] == 0 {
            return;
        }
        let half_w = w as f32 * 0.5;
        let half_h = h as f32 * 0.5;
        let cx = x as f32 + half_w;
        let cy = y as f32 + half_h;
        let r = radius.clamp(0.0, half_w.min(half_h));

        let x0 = x.max(0);
        let y0 = y.max(0);
        let x1 = (x + w).min(self.width as i32);
        let y1 = (y + h).min(self.height as i32);
        for py in y0..y1 {
            let fy = py as f32 + 0.5;
            for px in x0..x1 {
                let d = sdf_rounded_box(px as f32 + 0.5, fy, cx, cy, half_w, half_h, r);
                let cov_out = (0.5 - d).clamp(0.0, 1.0);
                if cov_out <= 0.0 {
                    continue;
                }
                let cov_in = (0.5 - (d + border_px)).clamp(0.0, 1.0);
                let ring_cov = (cov_out - cov_in).max(0.0);
                if ring_cov > 0.0 {
                    self.blend_pixel(px, py, with_scaled_alpha(color, ring_cov));
                }
            }
        }
    }

    /// Fill a circle with smooth analytical radial SDF antialiasing.
    fn fill_circle(&mut self, cx: f32, cy: f32, radius: f32, color: [u8; 4]) {
        if radius <= 0.0 || color[3] == 0 {
            return;
        }
        let x0 = ((cx - radius - 1.5).floor() as i32).max(0);
        let y0 = ((cy - radius - 1.5).floor() as i32).max(0);
        let x1 = ((cx + radius + 1.5).ceil() as i32).min(self.width as i32);
        let y1 = ((cy + radius + 1.5).ceil() as i32).min(self.height as i32);
        for py in y0..y1 {
            let dy = py as f32 + 0.5 - cy;
            for px in x0..x1 {
                let dist = (px as f32 + 0.5 - cx).hypot(dy);
                let cov = (0.5 - (dist - radius)).clamp(0.0, 1.0);
                if cov > 0.0 {
                    self.blend_pixel(px, py, with_scaled_alpha(color, cov));
                }
            }
        }
    }

    /// Paint a crisp antialiased status dot surrounded by a soft quadratic radial glow halo.
    fn fill_glow_dot(
        &mut self,
        cx: f32,
        cy: f32,
        core_r: f32,
        halo_r: f32,
        core_color: [u8; 4],
        halo_alpha: u8,
    ) {
        if halo_r > core_r && halo_alpha > 0 {
            let x0 = ((cx - halo_r - 1.0).floor() as i32).max(0);
            let y0 = ((cy - halo_r - 1.0).floor() as i32).max(0);
            let x1 = ((cx + halo_r + 1.0).ceil() as i32).min(self.width as i32);
            let y1 = ((cy + halo_r + 1.0).ceil() as i32).min(self.height as i32);
            let halo_base = [core_color[0], core_color[1], core_color[2], halo_alpha];
            for py in y0..y1 {
                let dy = py as f32 + 0.5 - cy;
                for px in x0..x1 {
                    let dist = (px as f32 + 0.5 - cx).hypot(dy);
                    if dist >= halo_r {
                        continue;
                    }
                    let t = (1.0 - dist / halo_r).clamp(0.0, 1.0);
                    let falloff = t * t;
                    if falloff > 0.0 {
                        self.blend_pixel(px, py, with_scaled_alpha(halo_base, falloff));
                    }
                }
            }
        }
        self.fill_circle(cx, cy, core_r, core_color);
    }

    /// Draw a capsule SDF antialiased line segment between `(x0, y0)` and `(x1, y1)`.
    #[allow(dead_code)]
    fn draw_line(&mut self, x0: f32, y0: f32, x1: f32, y1: f32, thickness: f32, color: [u8; 4]) {
        if thickness <= 0.0 || color[3] == 0 {
            return;
        }
        let half_t = (thickness * 0.5).max(0.5);
        let pad = half_t + 1.5;
        let min_x = (x0.min(x1) - pad).floor().max(0.0) as i32;
        let max_x = (x0.max(x1) + pad).ceil().min(self.width as f32) as i32;
        let min_y = (y0.min(y1) - pad).floor().max(0.0) as i32;
        let max_y = (y0.max(y1) + pad).ceil().min(self.height as f32) as i32;
        for py in min_y..max_y {
            let fy = py as f32 + 0.5;
            for px in min_x..max_x {
                let d = sdf_segment(px as f32 + 0.5, fy, x0, y0, x1, y1) - half_t;
                let cov = (0.5 - d).clamp(0.0, 1.0);
                if cov > 0.0 {
                    self.blend_pixel(px, py, with_scaled_alpha(color, cov));
                }
            }
        }
    }

    /// Draw a smooth translucent vertical gradient area fill beneath a monotonic-X sparkline
    /// polyline and composite an exact capsule-SDF antialiased curve on top, clipped cleanly
    /// inside the rounded sparkline well.
    #[allow(clippy::too_many_arguments)]
    fn draw_sparkline_curve(
        &mut self,
        well_x: i32,
        well_y: i32,
        well_w: i32,
        well_h: i32,
        well_r: f32,
        points: &[(f32, f32)],
        thickness: f32,
        stroke: [u8; 4],
    ) {
        if points.len() < 2 || well_w <= 2 || well_h <= 2 || stroke[3] == 0 {
            return;
        }
        let half_t = (thickness * 0.5).max(0.5);
        let pad = half_t + 1.5;
        let well_hw = well_w as f32 * 0.5;
        let well_hh = well_h as f32 * 0.5;
        let well_cx = well_x as f32 + well_hw;
        let well_cy = well_y as f32 + well_hh;
        let well_bottom = (well_y + well_h - 1) as f32;

        let x_start = (points[0].0 - pad).floor().max(well_x as f32).max(0.0) as i32;
        let x_end = (points[points.len() - 1].0 + pad)
            .ceil()
            .min((well_x + well_w) as f32)
            .min(self.width as f32) as i32;
        let y_start = well_y.max(0);
        let y_end = (well_y + well_h).min(self.height as i32);

        let mut seg_cursor = 0usize;
        let last_seg = points.len() - 2;

        for px in x_start..x_end {
            let fx = px as f32 + 0.5;
            while seg_cursor < last_seg && points[seg_cursor + 1].0 < fx - pad {
                seg_cursor += 1;
            }
            // Interpolate curve Y at `fx` when inside the plotted X range for area fill.
            let curve_y = if fx >= points[0].0 && fx <= points[points.len() - 1].0 {
                let mut idx = seg_cursor;
                while idx < last_seg && points[idx + 1].0 < fx {
                    idx += 1;
                }
                let (ax, ay) = points[idx];
                let (bx, by) = points[idx + 1];
                let t = if (bx - ax).abs() > 1e-4 {
                    ((fx - ax) / (bx - ax)).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                Some(ay + (by - ay) * t)
            } else {
                None
            };

            let mut seg_end = seg_cursor;
            while seg_end < last_seg && points[seg_end + 1].0 <= fx + pad {
                seg_end += 1;
            }
            let seg_end_inc = (seg_end + 1).min(last_seg);

            for py in y_start..y_end {
                let fy = py as f32 + 0.5;
                let well_d = sdf_rounded_box(fx, fy, well_cx, well_cy, well_hw, well_hh, well_r);
                let well_cov = (0.5 - well_d).clamp(0.0, 1.0);
                if well_cov <= 0.0 {
                    continue;
                }

                // Subtle vertical translucent area fill tapering from alpha 44 at the curve to 0 at bottom.
                if let Some(cy_curve) = curve_y
                    && fy > cy_curve
                    && well_bottom > cy_curve
                {
                    let frac = ((well_bottom - fy) / (well_bottom - cy_curve)).clamp(0.0, 1.0);
                    let area_a = (44.0 * frac * frac * well_cov).round().clamp(0.0, 255.0) as u8;
                    if area_a > 0 {
                        self.blend_pixel(px, py, [stroke[0], stroke[1], stroke[2], area_a]);
                    }
                }

                // Exact minimum capsule distance across overlapping segments avoids vertex over-blending.
                let mut min_d = f32::INFINITY;
                for i in seg_cursor..=seg_end_inc {
                    let (ax, ay) = points[i];
                    let (bx, by) = points[i + 1];
                    let d = sdf_segment(fx, fy, ax, ay, bx, by);
                    if d < min_d {
                        min_d = d;
                    }
                }
                let stroke_cov = (0.5 - (min_d - half_t)).clamp(0.0, 1.0) * well_cov;
                if stroke_cov > 0.0 {
                    self.blend_pixel(px, py, with_scaled_alpha(stroke, stroke_cov));
                }
            }
        }
    }

    /// Draw a sleek Concept B sweeping shimmer bar cleanly clipped inside a rounded track.
    #[allow(clippy::too_many_arguments)]
    fn draw_shimmer_track(
        &mut self,
        x: i32,
        y: i32,
        w: i32,
        h: i32,
        radius: f32,
        track_color: [u8; 4],
        fill_color: [u8; 4],
        sweep_start: f32,
        sweep_end: f32,
    ) {
        if w <= 0 || h <= 0 {
            return;
        }
        let half_w = w as f32 * 0.5;
        let half_h = h as f32 * 0.5;
        let cx = x as f32 + half_w;
        let cy = y as f32 + half_h;
        let r = radius.clamp(0.0, half_w.min(half_h));

        let s = sweep_start.clamp(0.0, 1.0);
        let e = sweep_end.clamp(s, 1.0);
        let seg_x0 = x as f32 + w as f32 * s;
        let seg_x1 = x as f32 + w as f32 * e;
        let seg_w = (seg_x1 - seg_x0).max(1.0);
        let seg_cx = (seg_x0 + seg_x1) * 0.5;
        let seg_hw = seg_w * 0.5;

        let x0 = x.max(0);
        let y0 = y.max(0);
        let x1 = (x + w).min(self.width as i32);
        let y1 = (y + h).min(self.height as i32);
        for py in y0..y1 {
            let fy = py as f32 + 0.5;
            for px in x0..x1 {
                let fx = px as f32 + 0.5;
                let track_d = sdf_rounded_box(fx, fy, cx, cy, half_w, half_h, r);
                let track_cov = (0.5 - track_d).clamp(0.0, 1.0);
                if track_cov <= 0.0 {
                    continue;
                }
                if track_color[3] > 0 {
                    self.blend_pixel(px, py, with_scaled_alpha(track_color, track_cov));
                }
                if fill_color[3] > 0 && seg_x1 > seg_x0 {
                    let seg_d = sdf_rounded_box(fx, fy, seg_cx, cy, seg_hw, half_h, r);
                    let seg_cov = (0.5 - seg_d).clamp(0.0, 1.0) * track_cov;
                    if seg_cov > 0.0 {
                        // Gentle edge taper along the sweeping shimmer so ends feel silky.
                        let u = ((fx - seg_x0) / seg_w).clamp(0.0, 1.0);
                        let edge = (u * 5.0).min((1.0 - u) * 5.0).clamp(0.0, 1.0);
                        let shimmer = 0.45 + 0.55 * edge;
                        self.blend_pixel(px, py, with_scaled_alpha(fill_color, seg_cov * shimmer));
                    }
                }
            }
        }
    }

    fn draw_text(&mut self, x: i32, y: i32, text: &str, scale: u32, color: [u8; 4]) {
        let s = scale.max(1) as i32;
        let adv = (GLYPH_ADVANCE * scale.max(1)) as i32;
        let mut cursor_x = x;
        for ch in text.chars() {
            let bitmap =
                glyph_bitmap(ch).unwrap_or([0x1F, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1F, 0x00]);
            for (row_idx, &bits) in bitmap.iter().enumerate() {
                for col_idx in 0..GLYPH_W {
                    if (bits & (1 << (GLYPH_W - 1 - col_idx))) != 0 {
                        let px = cursor_x + (col_idx as i32) * s;
                        let py = y + (row_idx as i32) * s;
                        self.fill_rect(px, py, s, s, color);
                    }
                }
            }
            cursor_x += adv;
        }
    }

    /// Draw primary Tier-1 text with crisp horizontal faux-bold overdraw (`+1px` at `0.55` alpha)
    /// while preserving exact cell advance and descender bounds.
    fn draw_text_bold(&mut self, x: i32, y: i32, text: &str, scale: u32, color: [u8; 4]) {
        let s = scale.max(1) as i32;
        let adv = (GLYPH_ADVANCE * scale.max(1)) as i32;
        let overdraw = with_scaled_alpha(color, 0.55);
        let mut cursor_x = x;
        for ch in text.chars() {
            let bitmap =
                glyph_bitmap(ch).unwrap_or([0x1F, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1F, 0x00]);
            for (row_idx, &bits) in bitmap.iter().enumerate() {
                let py = y + (row_idx as i32) * s;
                for col_idx in 0..GLYPH_W {
                    let mask = 1 << (GLYPH_W - 1 - col_idx);
                    if (bits & mask) != 0 {
                        let px = cursor_x + (col_idx as i32) * s;
                        self.fill_rect(px, py, s, s, color);
                        let next_lit =
                            col_idx + 1 < GLYPH_W && (bits & (1 << (GLYPH_W - 2 - col_idx))) != 0;
                        if !next_lit {
                            self.fill_rect(px + s, py, 1, s, overdraw);
                        }
                    }
                }
            }
            cursor_x += adv;
        }
    }

    fn draw_text_right_aligned(
        &mut self,
        right_x: i32,
        y: i32,
        text: &str,
        scale: u32,
        color: [u8; 4],
    ) {
        let text_w = measure_text_px(text, scale) as i32;
        self.draw_text(right_x - text_w, y, text, scale, color);
    }

    fn scale_all_alpha(&mut self, factor: f32) {
        let f = factor.clamp(0.0, 1.0);
        if (f - 1.0).abs() < 1e-4 {
            return;
        }
        for px in self.pixels.chunks_exact_mut(4) {
            px[3] = ((px[3] as f32) * f).round().clamp(0.0, 255.0) as u8;
        }
    }

    fn into_layer(self, x: i32, y: i32, generation: u64) -> NativeOverlayLayer {
        NativeOverlayLayer {
            x,
            y,
            width: self.width,
            height: self.height,
            rgba8: Arc::from(self.pixels),
            generation,
        }
    }
}

#[inline]
fn measure_text_px(text: &str, scale: u32) -> u32 {
    let chars = text.chars().count() as u32;
    if chars == 0 {
        return 0;
    }
    chars * GLYPH_ADVANCE * scale.max(1) - scale.max(1)
}

/// Rasterize the F3 performance HUD (`Minimal`, `Detailed`, or `Developer`) into a straight-alpha
/// RGBA8 [`NativeOverlayLayer`] sized and positioned in swapchain physical pixels.
///
/// Returns `None` when `level == PerfOverlayLevel::Off` or the swapchain surface extent is empty.
#[must_use]
pub(crate) fn rasterize_perf_hud_layer(
    level: PerfOverlayLevel,
    palette: &ThemePalette,
    history: &FrameTimeHistory,
    snap: &PerfHudSnapshot,
    surface_w: u32,
    surface_h: u32,
    generation: u64,
) -> Option<NativeOverlayLayer> {
    if level == PerfOverlayLevel::Off || surface_w == 0 || surface_h == 0 {
        return None;
    }
    let dark = palette.for_dark_overlay();
    let content = format_perf_hud_content(level, snap);
    let scale = overlay_pixel_scale(surface_w, surface_h);
    let corner_r = 6 * scale;
    let border_px = if scale >= 3 { 2 } else { 1 };
    let margin = 12 * scale;

    let bg = [12, 14, 18, 224];
    let border = [255, 255, 255, 28];
    let divider = [255, 255, 255, 24];
    let label_color = [152, 163, 180, 255];
    let muted_color = [118, 130, 148, 255];
    let value_color = [238, 243, 248, 255];
    let accent = rgb_a(dark.accent_bright, 255);
    let warn = AMBER_WARN;
    let tone_color = |tone: PerfHudValueTone| match tone {
        PerfHudValueTone::Normal => value_color,
        PerfHudValueTone::Muted => label_color,
        PerfHudValueTone::Warn => warn,
    };

    let fps_str = content.header_fps.trim();
    let ms_str = content.header_ms.trim();

    // Compact Minimal pill: tight sleek horizontal hug around `dot + 60.0 FPS · 16.67 ms`.
    if level == PerfOverlayLevel::Minimal {
        let pad_x = 10 * scale;
        let pad_y = 6 * scale;
        let dot_d = 6 * scale;
        let dot_gap = 6 * scale;
        let sep_gap = 6 * scale;
        let sep_w = measure_text_px("·", scale);

        let inner_w = dot_d
            + dot_gap
            + measure_text_px(fps_str, scale)
            + sep_gap
            + sep_w
            + sep_gap
            + measure_text_px(ms_str, scale);
        let inner_h = GLYPH_H * scale;
        let desired_w = inner_w + pad_x * 2;
        let desired_h = inner_h + pad_y * 2;

        let pos_x = margin.min(surface_w.saturating_sub(1));
        let pos_y = margin.min(surface_h.saturating_sub(1));
        let card_w = desired_w.min(surface_w.saturating_sub(pos_x).max(1));
        let card_h = desired_h.min(surface_h.saturating_sub(pos_y).max(1));

        let mut canvas = RgbaCanvas::new(card_w, card_h);
        canvas.fill_rounded_card(corner_r, border_px, bg, border);

        let left_x = pad_x as i32;
        let cur_y = pad_y as i32;
        let dot_color = if snap.frame_time_ms > 33.33 {
            warn
        } else {
            accent
        };
        let dot_cx = left_x as f32 + (dot_d as f32) * 0.5;
        let dot_cy = cur_y as f32 + ((7 * scale) as f32) * 0.5;
        canvas.fill_glow_dot(
            dot_cx,
            dot_cy,
            (2.4 * scale as f32).max(1.5),
            (5.2 * scale as f32).max(3.0),
            dot_color,
            78,
        );

        let fps_x = left_x + (dot_d + dot_gap) as i32;
        canvas.draw_text_bold(fps_x, cur_y, fps_str, scale, accent);
        let sep_x = fps_x + measure_text_px(fps_str, scale) as i32 + sep_gap as i32;
        canvas.draw_text(sep_x, cur_y + scale as i32, "·", scale, muted_color);
        let ms_x = sep_x + sep_w as i32 + sep_gap as i32;
        canvas.draw_text(ms_x, cur_y, ms_str, scale, value_color);

        return Some(canvas.into_layer(pos_x as i32, pos_y as i32, generation));
    }

    // Detailed & Developer tiers
    let pad_x = 10 * scale;
    let pad_y = 8 * scale;
    let line_h = (GLYPH_H + 4) * scale;
    let header_h = (GLYPH_H + 4) * scale;
    let key_val_gap = 12 * scale;
    let spark_h = 32 * scale;

    let low_header_val = content
        .one_percent_low
        .as_ref()
        .map(|row| (row.value.trim_end_matches(" FPS").trim(), row.tone));

    let mut header_w = measure_text_px(fps_str, scale) + 8 * scale + measure_text_px(ms_str, scale);
    if let Some((low_val, _)) = low_header_val {
        header_w += 10 * scale + measure_text_px("1%L ", scale) + measure_text_px(low_val, scale);
    }
    let mut inner_w = match level {
        PerfOverlayLevel::Detailed => header_w.max(216 * scale),
        PerfOverlayLevel::Developer => header_w.max(256 * scale),
        PerfOverlayLevel::Minimal | PerfOverlayLevel::Off => header_w,
    };
    let mut measure_row = |key: &str, val: &str| {
        let w = measure_text_px(key, scale) + key_val_gap + measure_text_px(val, scale);
        inner_w = inner_w.max(w);
    };
    for row in &content.detailed_rows {
        measure_row(row.key, &row.value);
    }
    for row in &content.developer_rows {
        measure_row(row.key, &row.value);
    }

    // Compute exact height.
    let mut inner_h = header_h;
    inner_h += 3 * scale; // breathing room below compact header
    inner_h += spark_h + 6 * scale; // sparkline well + bottom spacing
    if !content.detailed_rows.is_empty() {
        inner_h += (content.detailed_rows.len() as u32) * line_h - 4 * scale;
    }
    if level == PerfOverlayLevel::Developer {
        inner_h += 11 * scale; // top gap + hairline divider + bottom gap
        inner_h += line_h; // DEVELOPER micro-heading
        if !content.developer_rows.is_empty() {
            inner_h += (content.developer_rows.len() as u32) * line_h - 4 * scale;
        }
    }

    let desired_w = inner_w + pad_x * 2;
    let desired_h = inner_h + pad_y * 2;

    // Clamp cleanly inside tiny viewports so the layer stays 100% in-bounds.
    let pos_x = margin.min(surface_w.saturating_sub(1));
    let pos_y = margin.min(surface_h.saturating_sub(1));
    let max_w = surface_w.saturating_sub(pos_x).max(1);
    let max_h = surface_h.saturating_sub(pos_y).max(1);
    let card_w = desired_w.min(max_w);
    let card_h = desired_h.min(max_h);

    let mut canvas = RgbaCanvas::new(card_w, card_h);
    canvas.fill_rounded_card(corner_r, border_px, bg, border);

    let left_x = pad_x as i32;
    let right_x = (card_w.saturating_sub(pad_x)) as i32;
    let mut cur_y = pad_y as i32;

    // Compact header: bold FPS + crisp ms + right-aligned 1% low
    canvas.draw_text_bold(left_x, cur_y, fps_str, scale, accent);
    let ms_x = left_x + measure_text_px(fps_str, scale) as i32 + (8 * scale) as i32;
    canvas.draw_text(ms_x, cur_y, ms_str, scale, value_color);
    if let Some((low_val, low_tone)) = low_header_val {
        let low_val_w = measure_text_px(low_val, scale) as i32;
        let low_prefix = "1%L ";
        let low_prefix_w = measure_text_px(low_prefix, scale) as i32;
        let low_start_x = right_x - low_val_w - low_prefix_w;
        let ms_end_x = ms_x + measure_text_px(ms_str, scale) as i32;
        let gap = low_start_x - ms_end_x;
        if gap >= (8 * scale) as i32 && gap <= (20 * scale) as i32 {
            let sep_x = ms_end_x + gap / 2;
            canvas.fill_rect(
                sep_x,
                cur_y + scale as i32,
                border_px as i32,
                (6 * scale) as i32,
                [255, 255, 255, 36],
            );
        }
        canvas.draw_text(low_start_x, cur_y, low_prefix, scale, muted_color);
        canvas.draw_text_right_aligned(right_x, cur_y, low_val, scale, tone_color(low_tone));
    }
    cur_y += (header_h + 3 * scale) as i32;

    // Antialiased frametime sparkline well with translucent gradient fill, capsule stroke,
    // dashed 16.67ms / 33.33ms guides, and right-edge micro labels.
    let spark_w = (right_x - left_x).max(1);
    let spark_h_i = spark_h as i32;
    let well_r = (3 * scale) as i32;
    canvas.fill_rounded_rect(left_x, cur_y, spark_w, spark_h_i, well_r, [15, 19, 27, 232]);

    let samples = history.samples_vec();
    let max_ms = samples
        .iter()
        .copied()
        .fold(33.33_f32, f32::max)
        .clamp(20.0, 120.0);

    let label_scale = if scale >= 3 { 2 } else { 1 };
    let micro_label_w = measure_text_px("33.3", label_scale) as i32;
    let label_pad_r = (4 * scale) as i32;
    let show_micro_labels = spark_w >= micro_label_w + (36 * scale) as i32
        && spark_h_i >= (GLYPH_H * label_scale + 6) as i32;
    let plot_right_x = if show_micro_labels {
        right_x - micro_label_w - label_pad_r - (4 * scale) as i32
    } else {
        right_x - (2 * scale) as i32
    };
    let plot_left_x = left_x + (2 * scale) as i32;

    let usable_top = cur_y as f32 + (4 * scale) as f32;
    let usable_bot = (cur_y + spark_h_i) as f32 - (4 * scale) as f32;
    let usable_h = (usable_bot - usable_top).max(1.0);
    let ms_to_y = |ms: f32| -> f32 { usable_bot - (ms / max_ms).clamp(0.0, 1.0) * usable_h };

    let gy_16 = ms_to_y(16.67).round() as i32;
    let gy_33 = ms_to_y(33.33).round() as i32;

    // Subtle dashed horizontal guide lines at 16.67ms and 33.33ms.
    let guide_color = [148, 163, 184, 52];
    let dash_len = (3 * scale).max(2) as i32;
    let dash_step = dash_len * 2;
    let guide_h = border_px as i32;
    for gy in [gy_16, gy_33] {
        if gy <= cur_y || gy >= cur_y + spark_h_i - 1 {
            continue;
        }
        let mut gx = plot_left_x;
        while gx < plot_right_x {
            let seg = dash_len.min(plot_right_x - gx);
            canvas.fill_rect(gx, gy, seg, guide_h, guide_color);
            gx += dash_step;
        }
    }

    // Right-edge micro labels ("16.7" and "33.3") when height allows without overlap.
    if show_micro_labels {
        let label_h = (GLYPH_H * label_scale) as i32;
        let label_min_y = cur_y + 2;
        let label_max_y = cur_y + spark_h_i - label_h - 1;
        let y_for = |gy: i32| (gy - (7 * label_scale) as i32 / 2).clamp(label_min_y, label_max_y);
        let ly_16 = y_for(gy_16);
        let ly_33 = y_for(gy_33);
        let label_right = right_x - label_pad_r;
        let can_show_both = (ly_16 - ly_33).abs() >= label_h + 1;

        canvas.draw_text_right_aligned(label_right, ly_16, "16.7", label_scale, accent);
        if can_show_both {
            canvas.draw_text_right_aligned(label_right, ly_33, "33.3", label_scale, muted_color);
        }
    }

    // Smooth translucent gradient fill + capsule SDF sparkline curve.
    let plot_w = (plot_right_x - plot_left_x).max(0);
    if samples.len() >= 2 && plot_w >= 4 {
        let stroke = if history.latest_ms() > 33.33 {
            warn
        } else {
            accent
        };
        let step_x = plot_w as f32 / (samples.len() - 1) as f32;
        let mut pts = Vec::with_capacity(samples.len());
        for (i, &ms) in samples.iter().enumerate() {
            let px = plot_left_x as f32 + (i as f32) * step_x;
            let py = ms_to_y(ms);
            pts.push((px, py));
        }
        let stroke_thickness = (1.15 * scale as f32).clamp(1.2, 2.8);
        canvas.draw_sparkline_curve(
            left_x,
            cur_y,
            spark_w,
            spark_h_i,
            well_r as f32,
            &pts,
            stroke_thickness,
            stroke,
        );
    }

    // Crisp SDF antialiased hairline border around the sparkline well.
    canvas.stroke_rounded_rect(
        left_x,
        cur_y,
        spark_w,
        spark_h_i,
        well_r as f32,
        border_px as f32,
        [255, 255, 255, 20],
    );

    cur_y += spark_h_i + (6 * scale) as i32;

    for row in &content.detailed_rows {
        canvas.draw_text(left_x, cur_y, row.key, scale, label_color);
        canvas.draw_text_right_aligned(right_x, cur_y, &row.value, scale, tone_color(row.tone));
        cur_y += line_h as i32;
    }

    if level == PerfOverlayLevel::Developer {
        if !content.detailed_rows.is_empty() {
            cur_y -= (4 * scale) as i32;
        }
        cur_y += (5 * scale) as i32;
        canvas.fill_rect(
            left_x,
            cur_y,
            (right_x - left_x).max(0),
            border_px as i32,
            divider,
        );
        cur_y += (6 * scale) as i32;
        canvas.draw_text(left_x, cur_y, "DEVELOPER", scale, muted_color);
        cur_y += line_h as i32;
        for row in &content.developer_rows {
            canvas.draw_text(left_x, cur_y, row.key, scale, label_color);
            canvas.draw_text_right_aligned(right_x, cur_y, &row.value, scale, tone_color(row.tone));
            cur_y += line_h as i32;
        }
    }

    Some(canvas.into_layer(pos_x as i32, pos_y as i32, generation))
}

/// Rasterize the calm bottom-left shader compilation pill into a straight-alpha RGBA8
/// [`NativeOverlayLayer`] sized and positioned in swapchain physical pixels.
///
/// Mirrors `overlay::render_compilation_pill`: matte obsidian translucent card with a quiet
/// hairline border, bold `"Compiling shaders…"` headline, optional right-aligned rolling rate
/// suffix while active (or calm warm-amber `MM:SS` elapsed clock + reassurance sub-line during
/// `>= 3s` guest `Present` stalls), burst-gated detail lines (`in_burst > 0`), sleek bottom-edge
/// indeterminate shimmer track, and `fade_alpha`.
///
/// Returns `None` when `fade_alpha <= 0.0` (or non-finite) or the swapchain surface is empty.
#[must_use]
pub(crate) fn rasterize_compilation_pill_layer(
    palette: &ThemePalette,
    pill: &CompilationPillState,
    frame_stall: Option<Duration>,
    time_secs: f64,
    surface_w: u32,
    surface_h: u32,
    generation: u64,
) -> Option<NativeOverlayLayer> {
    if surface_w == 0 || surface_h == 0 || !pill.fade_alpha.is_finite() {
        return None;
    }
    let alpha = pill.fade_alpha.clamp(0.0, 1.0);
    if alpha <= 0.0 {
        return None;
    }

    let dark = palette.for_dark_overlay();
    let scale = overlay_pixel_scale(surface_w, surface_h);
    let corner_r = 0;
    let border_px = if scale >= 3 { 2 } else { 1 };
    let pad_x = 12 * scale;
    let pad_top = 8 * scale;
    let pad_bottom = 11 * scale;
    let margin = 12 * scale;
    let line_h = (GLYPH_H + 4) * scale;
    let dot_d = 6 * scale;
    let dot_gap = 6 * scale;
    let text_indent = dot_d + dot_gap;
    let bar_h = (2 * scale).max(2);

    let stalled_dur = if pill.active {
        frame_stall.filter(|&d| d >= COMPILATION_PILL_STALL_FEEDBACK_THRESHOLD)
    } else {
        None
    };
    let is_stalled = stalled_dur.is_some();

    let headline = COMPILATION_PILL_HEADLINE;
    let rate_text = if pill.active {
        format_pill_rate_suffix(pill.psos_per_sec)
            .map(|r| r.trim_start_matches("· ").trim().to_string())
    } else {
        None
    };
    let right_badge: Option<(String, [u8; 4])> = if let Some(rate) = rate_text {
        let color = if is_stalled {
            AMBER_WARN
        } else {
            rgb_a(dark.accent_bright, 255)
        };
        Some((rate, color))
    } else {
        stalled_dur.map(|d| (format_elapsed_mm_ss(d), AMBER_WARN))
    };

    let details = compilation_pill_detail_lines(
        pill.psos_prepared_in_burst,
        pill.psos_prepared_total,
        pill.created_in_burst,
        pill.total_created,
    );
    let stall_note = is_stalled.then_some(COMPILATION_PILL_STALL_NOTE);

    let mut header_w = text_indent + measure_text_px(headline, scale);
    if let Some((ref badge, _)) = right_badge {
        header_w += 10 * scale + measure_text_px(badge, scale);
    }
    let mut inner_w = header_w.max(220 * scale);
    for line in &details {
        inner_w = inner_w.max(text_indent + measure_text_px(line, scale));
    }
    if let Some(note) = stall_note {
        inner_w = inner_w.max(text_indent + measure_text_px(note, scale));
    }

    let sub_lines = details.len() as u32 + u32::from(stall_note.is_some());
    let inner_h = if sub_lines == 0 {
        GLYPH_H * scale
    } else {
        line_h + sub_lines * line_h - 4 * scale
    };
    let desired_w = inner_w + pad_x * 2;
    let desired_h = inner_h + pad_top + pad_bottom;

    // Anchor bottom-left with margin, clamped inside tiny viewports.
    let pos_x = margin.min(surface_w.saturating_sub(1));
    let max_w = surface_w.saturating_sub(pos_x).max(1);
    let card_w = desired_w.min(max_w);
    let card_h = desired_h.min(surface_h.max(1));
    let pos_y = surface_h.saturating_sub(card_h.saturating_add(margin));

    let fill = COMPILATION_PILL_FILL_RGBA;
    let border = COMPILATION_PILL_BORDER_RGBA;
    let headline_color = [242, 246, 250, 255];
    let detail_color = COMPILATION_PILL_DETAIL_RGBA;
    let stall_note_color = COMPILATION_PILL_STALL_NOTE_RGBA;
    let bar_track = COMPILATION_PILL_BAR_TRACK_RGBA;
    let accent_rgb = if is_stalled {
        AMBER_WARN
    } else {
        rgb_a(dark.accent_bright, 255)
    };
    let bar_fill = if is_stalled {
        AMBER_WARN
    } else {
        rgb_a(dark.accent, 255)
    };

    let pulse = 0.60 + 0.40 * (0.5 + 0.5 * (time_secs * 4.5).sin()) as f32;
    let dot_alpha = (255.0 * (0.76 + 0.24 * pulse)).round().clamp(0.0, 255.0) as u8;
    let halo_alpha = (96.0 * pulse).round().clamp(0.0, 255.0) as u8;
    let dot_color = [accent_rgb[0], accent_rgb[1], accent_rgb[2], dot_alpha];

    let mut canvas = RgbaCanvas::new(card_w, card_h);
    canvas.fill_rounded_card(corner_r, border_px, fill, border);

    let left_x = pad_x as i32;
    let right_x = (card_w.saturating_sub(pad_x)) as i32;
    let mut cur_y = pad_top as i32;

    // Pulsing square pixel-art indicator optically centered against cap height (rows 0..=6)
    let dot_y = cur_y + ((7 * scale).saturating_sub(dot_d) / 2) as i32;
    let halo_color = [accent_rgb[0], accent_rgb[1], accent_rgb[2], halo_alpha];
    canvas.fill_rect(left_x, dot_y, dot_d as i32, dot_d as i32, halo_color);
    let core_d = (4 * scale).min(dot_d).max(1);
    let core_inset = ((dot_d.saturating_sub(core_d)) / 2) as i32;
    canvas.fill_rect(
        left_x + core_inset,
        dot_y + core_inset,
        core_d as i32,
        core_d as i32,
        dot_color,
    );

    let text_x = left_x + text_indent as i32;
    canvas.draw_text_bold(text_x, cur_y, headline, scale, headline_color);
    if let Some((ref badge, badge_color)) = right_badge {
        canvas.draw_text_right_aligned(right_x, cur_y, badge, scale, badge_color);
    }
    cur_y += line_h as i32;

    for line in &details {
        canvas.draw_text(text_x, cur_y, line, scale, detail_color);
        cur_y += line_h as i32;
    }
    if let Some(note) = stall_note {
        canvas.draw_text(text_x, cur_y, note, scale, stall_note_color);
    }

    // Sharp pixel-art `2px * scale` bottom-edge sweeping shimmer track inset inside the border.
    let bar_inset_x = border_px.min(card_w / 3);
    let bar_w = card_w.saturating_sub(bar_inset_x * 2).max(1) as i32;
    let bar_y = card_h.saturating_sub(border_px + bar_h) as i32;
    let bar_r = 0.0;
    let (s, e) = indeterminate_sweep_span(time_secs, 0.34);
    canvas.draw_shimmer_track(
        bar_inset_x as i32,
        bar_y,
        bar_w,
        bar_h as i32,
        bar_r,
        bar_track,
        bar_fill,
        s,
        e,
    );

    canvas.scale_all_alpha(alpha);
    Some(canvas.into_layer(pos_x as i32, pos_y as i32, generation))
}

#[derive(PartialEq, Eq)]
struct HudCacheKey {
    surface: (u32, u32),
    palette_sig: (u32, u32),
    content: PerfHudFormattedContent,
    sparkline_sig: Vec<u16>,
}

#[derive(PartialEq, Eq)]
struct PillCacheKey {
    surface: (u32, u32),
    palette_sig: (u32, u32),
    created_in_burst: u64,
    total_created: u64,
    psos_prepared_in_burst: u64,
    psos_prepared_total: u64,
    active: bool,
    rate_tenths: Option<u32>,
    stall_secs: Option<u64>,
    fade_alpha_u8: u8,
    sweep_step: u32,
}

fn palette_signature(palette: &ThemePalette) -> (u32, u32) {
    let dark = palette.for_dark_overlay();
    let pack = |c: Color32| u32::from_le_bytes([c.r(), c.g(), c.b(), c.a()]);
    (
        pack(dark.accent) ^ pack(dark.accent_bright).rotate_left(13),
        pack(dark.border_subtle),
    )
}

fn quantize_sparkline(history: &FrameTimeHistory) -> Vec<u16> {
    history
        .samples_vec()
        .into_iter()
        .map(|ms| (ms * 10.0).round().clamp(0.0, 65_535.0) as u16)
        .collect()
}

/// Stateful per-window cache managing software-rasterized native overlay layers, throttling
/// steady-state re-rasterization and bumping [`NativeOverlayLayer::generation`] only when visual
/// content actually changes.
#[derive(Default)]
pub(crate) struct NativeOverlayManager {
    next_generation: u64,
    hud_cache: Option<NativeOverlayLayer>,
    hud_key: Option<HudCacheKey>,
    last_hud_raster_at: Option<Instant>,
    pill_cache: Option<NativeOverlayLayer>,
    pill_key: Option<PillCacheKey>,
    last_pill_raster_at: Option<Instant>,
    last_pushed_sig: Vec<(i32, i32, u32, u32, u64)>,
}

impl NativeOverlayManager {
    fn alloc_generation(&mut self) -> u64 {
        self.next_generation = self.next_generation.wrapping_add(1).max(1);
        self.next_generation
    }

    /// Build the active native overlay layer list for this frame and return `Some(layers)` ONLY
    /// when the layer set or any layer's position/size/generation changed since the last push.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn update_layers(
        &mut self,
        now: Instant,
        time_secs: f64,
        surface_w: u32,
        surface_h: u32,
        palette: &ThemePalette,
        perf_level: PerfOverlayLevel,
        history: &FrameTimeHistory,
        perf_snap: Option<&PerfHudSnapshot>,
        pill: Option<&CompilationPillState>,
        frame_stall: Option<Duration>,
    ) -> Option<Vec<NativeOverlayLayer>> {
        let pal_sig = palette_signature(palette);
        let mut layers = Vec::with_capacity(2);

        // Slot 0: F3 Performance HUD
        if perf_level != PerfOverlayLevel::Off
            && let Some(snap) = perf_snap
            && surface_w > 0
            && surface_h > 0
        {
            let content = format_perf_hud_content(perf_level, snap);
            let spark_sig = if perf_level == PerfOverlayLevel::Minimal {
                Vec::new()
            } else {
                quantize_sparkline(history)
            };
            let key = HudCacheKey {
                surface: (surface_w, surface_h),
                palette_sig: pal_sig,
                content,
                sparkline_sig: spark_sig,
            };
            let structural_change = self.hud_key.as_ref().is_none_or(|prev| {
                prev.surface != key.surface
                    || prev.palette_sig != key.palette_sig
                    || prev.content.level != key.content.level
            });
            let throttle_due = self
                .last_hud_raster_at
                .is_none_or(|t| now.saturating_duration_since(t) >= HUD_UPDATE_INTERVAL);
            let content_changed = self.hud_key.as_ref() != Some(&key);
            if self.hud_cache.is_none() || structural_change || (content_changed && throttle_due) {
                let generation = self.alloc_generation();
                self.hud_cache = rasterize_perf_hud_layer(
                    perf_level, palette, history, snap, surface_w, surface_h, generation,
                );
                self.hud_key = Some(key);
                self.last_hud_raster_at = Some(now);
            }
            if let Some(layer) = &self.hud_cache {
                layers.push(layer.clone());
            }
        } else {
            self.hud_cache = None;
            self.hud_key = None;
            self.last_hud_raster_at = None;
        }

        // Slot 1: Calm shader compilation pill
        if let Some(pill_state) = pill
            && pill_state.fade_alpha.is_finite()
            && pill_state.fade_alpha > 0.0
            && surface_w > 0
            && surface_h > 0
        {
            let sweep_step = if time_secs.is_finite() {
                (time_secs * 20.0).floor().rem_euclid(10_000.0) as u32
            } else {
                0
            };
            let rate_tenths = if pill_state.active {
                pill_state
                    .psos_per_sec
                    .filter(|v| v.is_finite() && *v > 0.0)
                    .map(|v| (v * 10.0).round().clamp(0.0, u32::MAX as f64) as u32)
            } else {
                None
            };
            let stall_secs = if pill_state.active {
                frame_stall
                    .filter(|&d| d >= COMPILATION_PILL_STALL_FEEDBACK_THRESHOLD)
                    .map(|d| d.as_secs())
            } else {
                None
            };
            let key = PillCacheKey {
                surface: (surface_w, surface_h),
                palette_sig: pal_sig,
                created_in_burst: pill_state.created_in_burst,
                total_created: pill_state.total_created,
                psos_prepared_in_burst: pill_state.psos_prepared_in_burst,
                psos_prepared_total: pill_state.psos_prepared_total,
                active: pill_state.active,
                rate_tenths,
                stall_secs,
                fade_alpha_u8: (pill_state.fade_alpha.clamp(0.0, 1.0) * 255.0).round() as u8,
                sweep_step,
            };
            let structural_change = self.pill_key.as_ref().is_none_or(|prev| {
                prev.surface != key.surface
                    || prev.palette_sig != key.palette_sig
                    || prev.created_in_burst != key.created_in_burst
                    || prev.psos_prepared_in_burst != key.psos_prepared_in_burst
                    || prev.stall_secs.is_some() != key.stall_secs.is_some()
            });
            let throttle_due = self
                .last_pill_raster_at
                .is_none_or(|t| now.saturating_duration_since(t) >= PILL_UPDATE_INTERVAL);
            let content_changed = self.pill_key.as_ref() != Some(&key);
            if self.pill_cache.is_none() || structural_change || (content_changed && throttle_due) {
                let generation = self.alloc_generation();
                self.pill_cache = rasterize_compilation_pill_layer(
                    palette,
                    pill_state,
                    frame_stall,
                    time_secs,
                    surface_w,
                    surface_h,
                    generation,
                );
                self.pill_key = Some(key);
                self.last_pill_raster_at = Some(now);
            }
            if let Some(layer) = &self.pill_cache {
                layers.push(layer.clone());
            }
        } else {
            self.pill_cache = None;
            self.pill_key = None;
            self.last_pill_raster_at = None;
        }

        let sig: Vec<(i32, i32, u32, u32, u64)> = layers
            .iter()
            .map(|l| (l.x, l.y, l.width, l.height, l.generation))
            .collect();
        if sig == self.last_pushed_sig {
            return None;
        }
        self.last_pushed_sig = sig;
        Some(layers)
    }

    /// Clear any active pushed layers (returning `Some(Vec::new())` once when non-empty) so
    /// switching to readback or hiding overlays never leaves stale textures on the presenter.
    pub(crate) fn clear_if_active(&mut self) -> Option<Vec<NativeOverlayLayer>> {
        self.hud_cache = None;
        self.hud_key = None;
        self.last_hud_raster_at = None;
        self.pill_cache = None;
        self.pill_key = None;
        self.last_pill_raster_at = None;
        if self.last_pushed_sig.is_empty() {
            return None;
        }
        self.last_pushed_sig.clear();
        Some(Vec::new())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::perf_hud::SystemMemorySnapshot;
    use crate::theme::ThemeId;
    use gantry_host_api::device::MemoryBudgetUsage;
    use nyxia_d3d12::trace::GpuExecutionMilestonesSnapshot;
    use nyxia_d3d12::{FssmEmitCounters, SessionHostResourceStats, ShaderCacheStats};

    fn sample_snapshot() -> PerfHudSnapshot {
        PerfHudSnapshot {
            fps: 60.0,
            frame_time_ms: 16.67,
            one_percent_low_fps: 55.2,
            cpu_frame_ms: Some(16.60),
            gpu_frame_ms: Some(0.42),
            gpu_util_pct: Some(48.0),
            dedicated_vram: Some(MemoryBudgetUsage {
                device_local_usage: 2 * 1024 * 1024 * 1024,
                device_local_budget: 8 * 1024 * 1024 * 1024,
            }),
            device_memory_budget: Some(8 * 1024 * 1024 * 1024),
            system_mem: SystemMemorySnapshot {
                process_ram_bytes: Some(512 * 1024 * 1024),
                system_ram_used_bytes: Some(12 * 1024 * 1024 * 1024),
                system_ram_total_bytes: Some(32 * 1024 * 1024 * 1024),
            },
            milestones: GpuExecutionMilestonesSnapshot::default(),
            resources: Some(SessionHostResourceStats::default()),
            shader_cache: Some(ShaderCacheStats::default()),
            fssm_fallbacks: FssmEmitCounters::default(),
            validation_errors: 0,
            guest_faults: Some(0),
            present_mode_label: "Native Vulkan (GPU overlay)",
            nyxia_sha: "abc1234",
            gantry_sha: "def5678",
        }
    }

    fn sample_history() -> FrameTimeHistory {
        let mut hist = FrameTimeHistory::new(64);
        for i in 0..32 {
            hist.push_frame_ms(14.0 + (i % 5) as f32 * 1.5);
        }
        hist
    }

    fn sample_pill(fade_alpha: f32) -> CompilationPillState {
        CompilationPillState {
            created_in_burst: 3,
            total_created: 9,
            psos_prepared_in_burst: 12,
            psos_prepared_total: 40,
            active: fade_alpha >= 1.0,
            psos_per_sec: Some(18.4),
            fade_alpha,
        }
    }

    #[test]
    fn bitmap_font_covers_all_printable_ascii_and_hud_pill_punctuation() {
        for b in 0x20u8..=0x7Eu8 {
            let ch = b as char;
            assert!(
                glyph_bitmap(ch).is_some(),
                "missing glyph for ASCII 0x{b:02X} ({ch:?})"
            );
        }
        for ch in ['·', '—', '…', '~', '/', '•'] {
            assert!(
                glyph_bitmap(ch).is_some(),
                "missing glyph for special char {ch:?}"
            );
        }

        // Verify every character emitted by Developer HUD (including ~ fallback) and pill has a glyph.
        let mut fallback_snap = sample_snapshot();
        fallback_snap.dedicated_vram = None;
        let content = format_perf_hud_content(PerfOverlayLevel::Developer, &fallback_snap);
        let mut all_text = vec![content.header_fps, content.header_ms];
        if let Some(row) = content.one_percent_low {
            all_text.push(row.key.to_string());
            all_text.push(row.value);
        }
        for row in content
            .detailed_rows
            .into_iter()
            .chain(content.developer_rows)
        {
            all_text.push(row.key.to_string());
            all_text.push(row.value);
        }
        all_text.push("Compiling shaders…".to_string());
        if let Some(rate) = format_pill_rate_suffix(Some(18.4)) {
            all_text.push(rate);
        }
        all_text.extend(compilation_pill_detail_lines(12, 40, 3, 9));

        for s in all_text {
            for ch in s.chars() {
                assert!(
                    glyph_bitmap(ch).is_some(),
                    "formatted string {s:?} contains unmapped char {ch:?}"
                );
            }
        }
    }

    #[test]
    fn rasterize_perf_hud_produces_bounded_nonempty_rgba8_for_all_tiers() {
        let palette = ThemeId::EmeraldDark.palette();
        let snap = sample_snapshot();
        let hist = sample_history();

        assert!(
            rasterize_perf_hud_layer(PerfOverlayLevel::Off, &palette, &hist, &snap, 1920, 1080, 1,)
                .is_none()
        );
        assert!(
            rasterize_perf_hud_layer(
                PerfOverlayLevel::Minimal,
                &palette,
                &hist,
                &snap,
                0,
                1080,
                1,
            )
            .is_none()
        );

        let mut prev_h = 0u32;
        for level in [
            PerfOverlayLevel::Minimal,
            PerfOverlayLevel::Detailed,
            PerfOverlayLevel::Developer,
        ] {
            let layer = rasterize_perf_hud_layer(level, &palette, &hist, &snap, 1920, 1080, 42)
                .expect("active tier must produce layer");
            assert_eq!(layer.generation, 42);
            assert!(layer.x >= 0 && layer.y >= 0);
            assert!(layer.width > 0 && layer.height > 0);
            assert!(layer.x as u32 + layer.width <= 1920);
            assert!(layer.y as u32 + layer.height <= 1080);
            assert_eq!(
                layer.rgba8.len(),
                (layer.width as usize) * (layer.height as usize) * 4
            );
            assert!(
                layer.rgba8.chunks_exact(4).any(|px| px[3] > 0),
                "tier {level:?} must have visible non-transparent pixels"
            );
            assert!(
                layer.height > prev_h,
                "tier {level:?} height ({}) should grow over previous ({prev_h})",
                layer.height
            );
            prev_h = layer.height;
        }
    }

    #[test]
    fn rasterize_perf_hud_and_pill_clamp_cleanly_on_tiny_viewports() {
        let palette = ThemeId::BlueDark.palette();
        let snap = sample_snapshot();
        let hist = sample_history();
        let pill = sample_pill(1.0);

        for (w, h) in [(64, 48), (120, 80), (1, 1)] {
            let hud = rasterize_perf_hud_layer(
                PerfOverlayLevel::Developer,
                &palette,
                &hist,
                &snap,
                w,
                h,
                1,
            )
            .expect("clamped hud");
            assert!(hud.x >= 0 && hud.y >= 0);
            assert!(hud.width >= 1 && hud.height >= 1);
            assert!(hud.x as u32 + hud.width <= w);
            assert!(hud.y as u32 + hud.height <= h);
            assert_eq!(hud.rgba8.len(), (hud.width * hud.height * 4) as usize);

            let p = rasterize_compilation_pill_layer(&palette, &pill, None, 1.25, w, h, 2)
                .expect("clamped pill");
            assert!(p.x >= 0 && p.y >= 0);
            assert!(p.width >= 1 && p.height >= 1);
            assert!(p.x as u32 + p.width <= w);
            assert!(p.y as u32 + p.height <= h);
            assert_eq!(p.rgba8.len(), (p.width * p.height * 4) as usize);
        }
    }

    #[test]
    fn rasterize_compilation_pill_respects_fade_alpha_burst_gating_and_sweep() {
        let palette = ThemeId::EmeraldDark.palette();
        // Zero or negative fade_alpha -> None (nothing drawn).
        assert!(
            rasterize_compilation_pill_layer(&palette, &sample_pill(0.0), None, 0.5, 1920, 1080, 1)
                .is_none()
        );
        assert!(
            rasterize_compilation_pill_layer(
                &palette,
                &sample_pill(-0.2),
                None,
                0.5,
                1920,
                1080,
                1,
            )
            .is_none()
        );
        assert!(
            rasterize_compilation_pill_layer(
                &palette,
                &sample_pill(f32::NAN),
                None,
                0.5,
                1920,
                1080,
                1,
            )
            .is_none()
        );

        let full =
            rasterize_compilation_pill_layer(&palette, &sample_pill(1.0), None, 0.5, 1920, 1080, 1)
                .expect("full pill");
        let half =
            rasterize_compilation_pill_layer(&palette, &sample_pill(0.5), None, 0.5, 1920, 1080, 2)
                .expect("half pill");
        let moved =
            rasterize_compilation_pill_layer(&palette, &sample_pill(1.0), None, 1.5, 1920, 1080, 3)
                .expect("swept pill");

        let max_alpha =
            |l: &NativeOverlayLayer| l.rgba8.chunks_exact(4).map(|p| p[3]).max().unwrap_or(0);
        assert!(max_alpha(&full) >= 200);
        // #1080: sharp pixel-art card corners must be opaque (no rounded transparent corner cutouts).
        for (cx, cy) in [
            (0, 0),
            (full.width - 1, 0),
            (0, full.height - 1),
            (full.width - 1, full.height - 1),
        ] {
            let idx = ((cy * full.width + cx) * 4 + 3) as usize;
            assert!(
                full.rgba8[idx] >= 200,
                "compilation pill corner ({cx}, {cy}) must be opaque, got alpha {}",
                full.rgba8[idx]
            );
        }
        assert!(max_alpha(&half) <= 130 && max_alpha(&half) >= 100);
        assert_ne!(
            full.rgba8, moved.rgba8,
            "indeterminate sweep bar / pulse must animate over time"
        );

        // In-flight pill with 0 burst completions has shorter height than pill with 2 detail lines.
        let bare = CompilationPillState {
            created_in_burst: 0,
            total_created: 10,
            psos_prepared_in_burst: 0,
            psos_prepared_total: 50,
            active: true,
            psos_per_sec: None,
            fade_alpha: 1.0,
        };
        let bare_layer =
            rasterize_compilation_pill_layer(&palette, &bare, None, 0.5, 1920, 1080, 4)
                .expect("bare");
        assert!(bare_layer.height < full.height);
    }

    #[test]
    fn overlay_manager_bumps_generation_only_when_content_changes() {
        let palette = ThemeId::EmeraldDark.palette();
        let snap = sample_snapshot();
        let hist = sample_history();
        let t0 = Instant::now();
        let mut mgr = NativeOverlayManager::default();

        // First call emits HUD layer.
        let first = mgr
            .update_layers(
                t0,
                0.0,
                1920,
                1080,
                &palette,
                PerfOverlayLevel::Minimal,
                &hist,
                Some(&snap),
                None,
                None,
            )
            .expect("initial hud push");
        assert_eq!(first.len(), 1);
        let gen1 = first[0].generation;

        // Identical frame even past throttle -> None (no redundant push or generation bump).
        assert!(
            mgr.update_layers(
                t0 + Duration::from_secs(1),
                1.0,
                1920,
                1080,
                &palette,
                PerfOverlayLevel::Minimal,
                &hist,
                Some(&snap),
                None,
                None,
            )
            .is_none()
        );

        // Tier change -> immediate push with incremented generation.
        let second = mgr
            .update_layers(
                t0 + Duration::from_secs(1) + Duration::from_millis(5),
                1.005,
                1920,
                1080,
                &palette,
                PerfOverlayLevel::Detailed,
                &hist,
                Some(&snap),
                None,
                None,
            )
            .expect("tier change pushes immediately");
        assert_eq!(second.len(), 1);
        assert!(second[0].generation > gen1);

        // Clear when active -> emits empty Vec once, then None.
        let cleared = mgr.clear_if_active().expect("first clear emits empty");
        assert!(cleared.is_empty());
        assert!(mgr.clear_if_active().is_none());
    }

    #[test]
    fn compilation_pill_stall_feedback_shifts_to_amber_and_shows_reassurance() {
        for ch in "Large shader in progress…00:14".chars() {
            assert!(
                glyph_bitmap(ch).is_some(),
                "stall feedback string contains unmapped glyph {ch:?}"
            );
        }

        let palette = ThemeId::EmeraldDark.palette();
        let mut pill = sample_pill(1.0);
        pill.psos_per_sec = None;

        let normal = rasterize_compilation_pill_layer(
            &palette,
            &pill,
            Some(Duration::from_millis(2900)),
            0.5,
            1920,
            1080,
            1,
        )
        .expect("sub-threshold pill");
        let stalled = rasterize_compilation_pill_layer(
            &palette,
            &pill,
            Some(Duration::from_secs(14)),
            0.5,
            1920,
            1080,
            2,
        )
        .expect("stalled pill");

        // Sub-3s stall stays identical to no stall.
        let unstalled = rasterize_compilation_pill_layer(&palette, &pill, None, 0.5, 1920, 1080, 3)
            .expect("unstalled pill");
        assert_eq!(normal.rgba8, unstalled.rgba8);

        // >= 3s stall adds the reassurance sub-line (growing height) and shifts accent pixels to amber.
        assert!(
            stalled.height > normal.height,
            "stall feedback must add reassurance sub-line ({} vs {})",
            stalled.height,
            normal.height
        );
        let has_amber_pixel = stalled
            .rgba8
            .chunks_exact(4)
            .any(|p| p[3] >= 180 && p[0] >= 220 && p[1] >= 130 && p[1] <= 190 && p[2] <= 50);
        assert!(
            has_amber_pixel,
            "stalled pill must paint warm amber accent pixels"
        );
        let normal_has_amber = normal
            .rgba8
            .chunks_exact(4)
            .any(|p| p[3] >= 180 && p[0] >= 220 && p[1] >= 130 && p[1] <= 190 && p[2] <= 50);
        assert!(
            !normal_has_amber,
            "normal emerald pill must not paint amber stall pixels"
        );

        // Settling / fading pill (`active == false`) never enters stall mode.
        let fading = sample_pill(0.55);
        let fading_no_stall =
            rasterize_compilation_pill_layer(&palette, &fading, None, 0.5, 1920, 1080, 4)
                .expect("fading");
        let fading_with_stall = rasterize_compilation_pill_layer(
            &palette,
            &fading,
            Some(Duration::from_secs(14)),
            0.5,
            1920,
            1080,
            5,
        )
        .expect("fading with stall");
        assert_eq!(fading_no_stall.rgba8, fading_with_stall.rgba8);

        // Manager immediately bumps generation when entering stall and when elapsed seconds tick.
        let t0 = Instant::now();
        let hist = sample_history();
        let mut mgr = NativeOverlayManager::default();
        let l1 = mgr
            .update_layers(
                t0,
                0.5,
                1920,
                1080,
                &palette,
                PerfOverlayLevel::Off,
                &hist,
                None,
                Some(&pill),
                Some(Duration::from_secs(2)),
            )
            .expect("initial pill");
        let l2 = mgr
            .update_layers(
                t0 + Duration::from_millis(10),
                0.5,
                1920,
                1080,
                &palette,
                PerfOverlayLevel::Off,
                &hist,
                None,
                Some(&pill),
                Some(Duration::from_secs(3)),
            )
            .expect("entering stall must trigger immediate structural push");
        assert!(l2[0].generation > l1[0].generation);
        assert!(l2[0].height > l1[0].height);

        let l3 = mgr
            .update_layers(
                t0 + Duration::from_millis(260),
                0.5,
                1920,
                1080,
                &palette,
                PerfOverlayLevel::Off,
                &hist,
                None,
                Some(&pill),
                Some(Duration::from_secs(4)),
            )
            .expect("ticking stall clock must refresh layer");
        assert!(l3[0].generation > l2[0].generation);
    }

    #[test]
    fn light_theme_resolves_for_dark_overlay_high_contrast_accents() {
        let light = ThemeId::EmeraldLight.palette();
        let dark = ThemeId::EmeraldDark.palette();
        assert_eq!(palette_signature(&light), palette_signature(&dark));

        let snap = sample_snapshot();
        let hist = sample_history();
        let pill = sample_pill(1.0);

        for level in [
            PerfOverlayLevel::Minimal,
            PerfOverlayLevel::Detailed,
            PerfOverlayLevel::Developer,
        ] {
            let hud_light =
                rasterize_perf_hud_layer(level, &light, &hist, &snap, 1920, 1080, 1).expect("hud");
            let hud_dark =
                rasterize_perf_hud_layer(level, &dark, &hist, &snap, 1920, 1080, 1).expect("hud");
            assert_eq!(
                hud_light.rgba8, hud_dark.rgba8,
                "Light theme HUD tier {level:?} must match dark-overlay high-contrast palette"
            );
        }

        let pill_light = rasterize_compilation_pill_layer(&light, &pill, None, 0.75, 1920, 1080, 2)
            .expect("pill");
        let pill_dark = rasterize_compilation_pill_layer(&dark, &pill, None, 0.75, 1920, 1080, 2)
            .expect("pill");
        assert_eq!(
            pill_light.rgba8, pill_dark.rgba8,
            "Light theme compilation pill must match dark-overlay high-contrast palette"
        );
    }

    #[test]
    fn sdf_rounded_card_produces_smooth_antialiased_corner_coverage() {
        let mut canvas = RgbaCanvas::new(120, 48);
        let fill = [12, 14, 18, 224];
        let border = [255, 255, 255, 28];
        canvas.fill_rounded_card(12, 1, fill, border);

        // Top-left corner pixel (0, 0) must stay transparent outside the rounded arc.
        assert_eq!(canvas.pixels[3], 0);
        // Corner region must contain smooth intermediate partial-alpha pixels (0 < a < 210).
        let mut partial_count = 0usize;
        for py in 0..14 {
            for px in 0..14 {
                let a = canvas.pixels[((py * canvas.width + px) * 4 + 3) as usize];
                if a > 0 && a < 210 {
                    partial_count += 1;
                }
            }
        }
        assert!(
            partial_count >= 4,
            "SDF rounded card corner must have smooth AA intermediate alpha pixels (found {partial_count})"
        );
    }

    #[test]
    fn lowercase_descender_glyphs_align_x_height_and_descend_below_baseline() {
        let first_nonzero_row = |rows: [u8; 8]| rows.iter().position(|&b| b != 0);
        let last_nonzero_row = |rows: [u8; 8]| rows.iter().rposition(|&b| b != 0);

        let x_height_top = first_nonzero_row(glyph_bitmap('o').expect("o glyph"));
        assert_eq!(x_height_top, Some(2));
        for ch in ['a', 'e', 'o'] {
            let rows = glyph_bitmap(ch).expect("reference lowercase glyph");
            assert_eq!(
                first_nonzero_row(rows),
                x_height_top,
                "reference glyph {ch:?} top row"
            );
            assert_eq!(
                last_nonzero_row(rows),
                Some(6),
                "reference glyph {ch:?} should end on baseline row 6"
            );
            assert_eq!(
                rows[7], 0,
                "reference glyph {ch:?} must have zero pixels on descender row 7"
            );
        }

        // Bowl-bearing lowercase descenders must align their top row with o/a/e (row 2).
        for ch in ['p', 'q', 'g', 'y'] {
            let rows = glyph_bitmap(ch).expect("descender glyph");
            assert_eq!(
                first_nonzero_row(rows),
                x_height_top,
                "descender glyph {ch:?} x-height top row must match o/a/e"
            );
        }

        // All five lowercase descenders must place descender pixels on row 7 strictly below baseline row 6.
        for ch in ['p', 'q', 'g', 'y', 'j'] {
            let rows = glyph_bitmap(ch).expect("descender glyph");
            assert_ne!(
                rows[7], 0,
                "descender glyph {ch:?} must have pixels on descender row 7"
            );
            assert_eq!(
                last_nonzero_row(rows),
                Some(7),
                "descender glyph {ch:?} must extend strictly below baseline row 6"
            );
        }

        // 'j' keeps its dot on row 0 and stem start on row 2 matching 'i'.
        let i_rows = glyph_bitmap('i').expect("i glyph");
        let j_rows = glyph_bitmap('j').expect("j glyph");
        assert_ne!(i_rows[0], 0);
        assert_ne!(j_rows[0], 0);
        assert_eq!(j_rows[1], 0);
        assert_ne!(j_rows[2], 0);
        assert_eq!(j_rows[7], 0x0C);

        // Non-descender printable ASCII and overlay punctuation remain strictly within rows 0..=6.
        for b in 0x20u8..=0x7Eu8 {
            let ch = b as char;
            if matches!(ch, 'g' | 'j' | 'p' | 'q' | 'y') {
                continue;
            }
            let rows = glyph_bitmap(ch).expect("printable ASCII glyph");
            assert_eq!(
                rows[7], 0,
                "non-descender glyph {ch:?} must have 0x00 on row 7"
            );
        }
        for ch in ['·', '—', '…', '•'] {
            let rows = glyph_bitmap(ch).expect("overlay punctuation glyph");
            assert_eq!(
                rows[7], 0,
                "punctuation glyph {ch:?} must have 0x00 on row 7"
            );
        }
    }

    #[test]
    fn rendering_descender_strings_writes_descender_band_in_bounds() {
        for scale in [1u32, 2, 3] {
            for text in ["Preparing graphics pipelines...", "Prepared"] {
                let text_w = measure_text_px(text, scale);
                let pad_x = 4 * scale;
                let pad_y = 2 * scale;
                let canvas_w = text_w + pad_x * 2;
                let canvas_h = GLYPH_H * scale + pad_y * 2;
                let mut canvas = RgbaCanvas::new(canvas_w, canvas_h);
                canvas.draw_text(
                    pad_x as i32,
                    pad_y as i32,
                    text,
                    scale,
                    [238, 243, 248, 255],
                );

                let desc_y0 = pad_y + 7 * scale;
                let desc_y1 = pad_y + 8 * scale;
                assert!(
                    desc_y1 <= canvas.height,
                    "descender band [{desc_y0}..{desc_y1}) must fit inside canvas height {}",
                    canvas.height
                );

                // Every scanline of the scaled descender band must have non-zero alpha.
                for py in desc_y0..desc_y1 {
                    let row_has_alpha = (0..canvas.width).any(|px| {
                        let idx = ((py * canvas.width + px) * 4) as usize;
                        canvas.pixels[idx + 3] > 0
                    });
                    assert!(
                        row_has_alpha,
                        "text {text:?} at scale {scale} missing descender alpha on scanline {py}"
                    );
                }

                // Specifically verify descender characters draw into the descender band while
                // baseline-only lowercase letters ('a', 'e', 'o') leave it transparent.
                let adv = GLYPH_ADVANCE * scale;
                for (char_idx, ch) in text.chars().enumerate() {
                    let x0 = pad_x + (char_idx as u32) * adv;
                    let x1 = (x0 + GLYPH_W * scale).min(canvas.width);
                    let cell_has_descender_alpha = (desc_y0..desc_y1).any(|py| {
                        (x0..x1).any(|px| {
                            let idx = ((py * canvas.width + px) * 4) as usize;
                            canvas.pixels[idx + 3] > 0
                        })
                    });
                    if matches!(ch, 'g' | 'j' | 'p' | 'q' | 'y') {
                        assert!(
                            cell_has_descender_alpha,
                            "char {ch:?} at index {char_idx} in {text:?} (scale {scale}) must paint descender band"
                        );
                    } else if matches!(ch, 'a' | 'e' | 'o') {
                        assert!(
                            !cell_has_descender_alpha,
                            "char {ch:?} at index {char_idx} in {text:?} (scale {scale}) must not paint descender band"
                        );
                    }
                }
            }
        }
    }

    #[test]
    #[ignore = "writes visual preview PNGs to NYXIA_NATIVE_OVERLAY_PREVIEW_DIR"]
    fn dump_slice5_native_overlay_previews() {
        use std::fs;
        use std::path::PathBuf;

        use crate::headless_png::{composite_native_layers_rgba, encode_rgba_png};

        let out_dir = std::env::var_os("NYXIA_NATIVE_OVERLAY_PREVIEW_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| std::env::temp_dir().join("nyxia-slice5-preview"));
        fs::create_dir_all(&out_dir).expect("create preview output dir");

        let dark = ThemeId::EmeraldDark.palette();
        let light = ThemeId::EmeraldLight.palette();
        let snap = sample_snapshot();
        let mut hist = FrameTimeHistory::new(96);
        for i in 0..72 {
            let wave = ((i as f32) * 0.28).sin() * 1.6 + ((i as f32) * 0.11).cos() * 0.9;
            let spike = if i == 44 { 6.5 } else { 0.0 };
            hist.push_frame_ms(16.4 + wave + spike);
        }

        let backdrop = [9, 11, 15, 255];

        let reposition = |mut layer: NativeOverlayLayer, x: i32, y: i32| -> NativeOverlayLayer {
            layer.x = x;
            layer.y = y;
            layer
        };

        let write_preview = |name: &str, w: usize, h: usize, layers: &[NativeOverlayLayer]| {
            let rgba = composite_native_layers_rgba(w, h, backdrop, layers);
            let png = encode_rgba_png(w, h, &rgba).expect("encode preview png");
            let path = out_dir.join(name);
            fs::write(&path, png).expect("write preview png");
            println!("wrote {} ({w}x{h})", path.display());
        };

        // 1. Minimal HUD at 1080p (scale=2)
        let minimal = rasterize_perf_hud_layer(
            PerfOverlayLevel::Minimal,
            &dark,
            &hist,
            &snap,
            1920,
            1080,
            1,
        )
        .expect("minimal hud");
        let mx = ((640 - minimal.width as i32) / 2).max(16);
        let my = ((180 - minimal.height as i32) / 2).max(16);
        write_preview(
            "after_native_hud_1080p_minimal.png",
            640,
            180,
            &[reposition(minimal, mx, my)],
        );

        // 2. Detailed HUD at 1080p (scale=2)
        let detailed = rasterize_perf_hud_layer(
            PerfOverlayLevel::Detailed,
            &dark,
            &hist,
            &snap,
            1920,
            1080,
            2,
        )
        .expect("detailed hud");
        let dx = ((720 - detailed.width as i32) / 2).max(16);
        let dy = ((520 - detailed.height as i32) / 2).max(16);
        write_preview(
            "after_native_hud_1080p_detailed.png",
            720,
            520,
            &[reposition(detailed, dx, dy)],
        );

        // 3. Developer HUD at 1080p (scale=2)
        let dev = rasterize_perf_hud_layer(
            PerfOverlayLevel::Developer,
            &dark,
            &hist,
            &snap,
            1920,
            1080,
            3,
        )
        .expect("developer hud");
        let vx = ((820 - dev.width as i32) / 2).max(16);
        let vy = ((720 - dev.height as i32) / 2).max(16);
        write_preview(
            "after_native_hud_1080p_developer.png",
            820,
            720,
            &[reposition(dev, vx, vy)],
        );

        // 4. Compilation Pill States Composite Board (960x680 at scale=2)
        let make_caption = |text: &str, x: i32, y: i32, generation: u64| -> NativeOverlayLayer {
            let scale = 2u32;
            let w = measure_text_px(text, scale) + 4;
            let h = GLYPH_H * scale + 2;
            let mut c = RgbaCanvas::new(w, h);
            c.draw_text(0, 0, text, scale, [132, 145, 164, 255]);
            c.into_layer(x, y, generation)
        };

        let active_pill = CompilationPillState {
            created_in_burst: 3,
            total_created: 9,
            psos_prepared_in_burst: 12,
            psos_prepared_total: 40,
            active: true,
            psos_per_sec: Some(18.4),
            fade_alpha: 1.0,
        };
        let stall_pill = CompilationPillState {
            created_in_burst: 0,
            total_created: 14,
            psos_prepared_in_burst: 12,
            psos_prepared_total: 40,
            active: true,
            psos_per_sec: None,
            fade_alpha: 1.0,
        };
        let fade_pill = CompilationPillState {
            created_in_burst: 0,
            total_created: 9,
            psos_prepared_in_burst: 40,
            psos_prepared_total: 40,
            active: false,
            psos_per_sec: None,
            fade_alpha: 0.55,
        };

        let p_active =
            rasterize_compilation_pill_layer(&dark, &active_pill, None, 0.75, 1920, 1080, 10)
                .expect("active pill");
        let p_stall = rasterize_compilation_pill_layer(
            &dark,
            &stall_pill,
            Some(Duration::from_secs(14)),
            1.15,
            1920,
            1080,
            11,
        )
        .expect("stall pill");
        let p_fade = rasterize_compilation_pill_layer(&dark, &fade_pill, None, 1.8, 1920, 1080, 12)
            .expect("fade pill");
        let p_light =
            rasterize_compilation_pill_layer(&light, &active_pill, None, 0.75, 1920, 1080, 13)
                .expect("light-theme dark-overlay pill");

        let mut board_layers = Vec::new();
        let mut cy = 28i32;
        let lx = 48i32;
        for (idx, (label, layer)) in [
            ("1. ACTIVE BURST (1080P, 2X)", p_active),
            ("2. WORLD-LOAD STALL (00:14, WARM AMBER)", p_stall),
            ("3. SETTLING / FADE (55% OPACITY)", p_fade),
            ("4. EMERALDLIGHT -> FOR_DARK_OVERLAY() PROOF", p_light),
        ]
        .into_iter()
        .enumerate()
        {
            board_layers.push(make_caption(label, lx, cy, 100 + idx as u64));
            cy += 24;
            let lh = layer.height as i32;
            board_layers.push(reposition(layer, lx, cy));
            cy += lh + 26;
        }
        write_preview(
            "after_native_pills_1080p_states.png",
            960,
            680,
            &board_layers,
        );

        // 5. 4K Compilation Pill (scale=3)
        let pill_4k =
            rasterize_compilation_pill_layer(&dark, &active_pill, None, 0.85, 3840, 2160, 20)
                .expect("4k pill");
        let px4 = ((960 - pill_4k.width as i32) / 2).max(20);
        let py4 = ((280 - pill_4k.height as i32) / 2).max(20);
        write_preview(
            "after_native_pill_4k.png",
            960,
            280,
            &[reposition(pill_4k, px4, py4)],
        );
    }
}
