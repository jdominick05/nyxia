//! Pure-Rust software RGBA8 subrect rasterizer for GPU-composited non-interactive overlays
//! (`F3` performance HUD and calm shader compilation pill) presented directly on the native
//! Vulkan swapchain without CPU readback.

use std::sync::Arc;
use std::time::{Duration, Instant};

use egui::Color32;
use nyxia_d3d12::NativeOverlayLayer;

use crate::game_window::CompilationPillState;
use crate::overlay::{
    compilation_pill_detail_lines, format_pill_rate_suffix, indeterminate_sweep_span,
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

    fn fill_rounded_card(&mut self, radius: u32, border_px: u32, fill: [u8; 4], border: [u8; 4]) {
        let w = self.width as i32;
        let h = self.height as i32;
        let r = (radius as i32).min(w / 2).min(h / 2).max(0);
        let bw = (border_px as i32).max(1);
        let r_sq = r * r;
        let inner_r = (r - bw).max(0);
        let inner_r_sq = inner_r * inner_r;

        for py in 0..h {
            for px in 0..w {
                let dx = if px < r {
                    r - 1 - px
                } else if px >= w - r {
                    px - (w - r)
                } else {
                    0
                };
                let dy = if py < r {
                    r - 1 - py
                } else if py >= h - r {
                    py - (h - r)
                } else {
                    0
                };
                let dist_sq = dx * dx + dy * dy;
                if r > 0 && dist_sq > r_sq {
                    continue;
                }
                let on_edge = px < bw || py < bw || px >= w - bw || py >= h - bw;
                let in_corner_ring = r > 0 && dx > 0 && dy > 0 && dist_sq >= inner_r_sq;
                let color = if on_edge || in_corner_ring {
                    border
                } else {
                    fill
                };
                let idx = ((py as u32 * self.width + px as u32) * 4) as usize;
                self.pixels[idx..idx + 4].copy_from_slice(&color);
            }
        }
    }

    fn fill_rounded_rect(&mut self, x: i32, y: i32, w: i32, h: i32, radius: i32, color: [u8; 4]) {
        if w <= 0 || h <= 0 || color[3] == 0 {
            return;
        }
        let r = radius.min(w / 2).min(h / 2).max(0);
        let r_sq = r * r;
        for ly in 0..h {
            for lx in 0..w {
                let dx = if lx < r {
                    r - 1 - lx
                } else if lx >= w - r {
                    lx - (w - r)
                } else {
                    0
                };
                let dy = if ly < r {
                    r - 1 - ly
                } else if ly >= h - r {
                    ly - (h - r)
                } else {
                    0
                };
                if r > 0 && dx * dx + dy * dy > r_sq {
                    continue;
                }
                self.blend_pixel(x + lx, y + ly, color);
            }
        }
    }

    fn fill_circle(&mut self, cx: i32, cy: i32, radius: i32, color: [u8; 4]) {
        if radius <= 0 || color[3] == 0 {
            return;
        }
        let r_sq = radius * radius;
        for dy in -radius..=radius {
            for dx in -radius..=radius {
                if dx * dx + dy * dy <= r_sq {
                    self.blend_pixel(cx + dx, cy + dy, color);
                }
            }
        }
    }

    fn draw_line(&mut self, x0: i32, y0: i32, x1: i32, y1: i32, thickness: i32, color: [u8; 4]) {
        let dx = (x1 - x0).abs();
        let dy = -(y1 - y0).abs();
        let sx = if x0 < x1 { 1 } else { -1 };
        let sy = if y0 < y1 { 1 } else { -1 };
        let mut err = dx + dy;
        let mut x = x0;
        let mut y = y0;
        let half = (thickness - 1).max(0) / 2;
        loop {
            for oy in -half..=(thickness - 1 - half).max(0) {
                for ox in -half..=(thickness - 1 - half).max(0) {
                    self.blend_pixel(x + ox, y + oy, color);
                }
            }
            if x == x1 && y == y1 {
                break;
            }
            let e2 = 2 * err;
            if e2 >= dy {
                err += dy;
                x += sx;
            }
            if e2 <= dx {
                err += dx;
                y += sy;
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
    let content = format_perf_hud_content(level, snap);
    let scale = overlay_pixel_scale(surface_w, surface_h);
    let pad_x = 8 * scale;
    let pad_y = 6 * scale;
    let margin = 10 * scale;
    let line_h = (GLYPH_H + 3) * scale;
    let header_h = (GLYPH_H + 4) * scale;
    let key_val_gap = 12 * scale;
    let spark_h = 28 * scale;

    // Measure required inner width from the formatted rows.
    let header_w = measure_text_px(&content.header_fps, scale)
        + 10 * scale
        + measure_text_px(&content.header_ms, scale);
    let mut inner_w = match level {
        PerfOverlayLevel::Minimal => header_w.max(118 * scale),
        PerfOverlayLevel::Detailed => header_w.max(210 * scale),
        PerfOverlayLevel::Developer => header_w.max(250 * scale),
        PerfOverlayLevel::Off => 0,
    };
    let mut measure_row = |key: &str, val: &str| {
        let w = measure_text_px(key, scale) + key_val_gap + measure_text_px(val, scale);
        inner_w = inner_w.max(w);
    };
    if let Some(row) = &content.one_percent_low {
        measure_row(row.key, &row.value);
    }
    for row in &content.detailed_rows {
        measure_row(row.key, &row.value);
    }
    for row in &content.developer_rows {
        measure_row(row.key, &row.value);
    }

    // Compute exact height.
    let mut inner_h = header_h;
    if level != PerfOverlayLevel::Minimal {
        inner_h += 2 * scale; // small gap after header
        if content.one_percent_low.is_some() {
            inner_h += line_h;
        }
        inner_h += spark_h + 4 * scale;
        inner_h += (content.detailed_rows.len() as u32) * line_h;
    }
    if level == PerfOverlayLevel::Developer {
        inner_h += 6 * scale; // separator + spacing
        inner_h += line_h; // DEVELOPER heading
        inner_h += (content.developer_rows.len() as u32) * line_h;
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

    let bg = [8, 11, 16, 205];
    let border = rgb_a(palette.border_subtle, 180);
    let label_color = [165, 178, 196, 255];
    let value_color = [238, 243, 248, 255];
    let accent = rgb_a(palette.accent_bright, 255);
    let warn = [245, 184, 65, 255];
    let tone_color = |tone: PerfHudValueTone| match tone {
        PerfHudValueTone::Normal => value_color,
        PerfHudValueTone::Muted => label_color,
        PerfHudValueTone::Warn => warn,
    };

    let mut canvas = RgbaCanvas::new(card_w, card_h);
    canvas.fill_rounded_card(4 * scale, scale.min(2), bg, border);

    let left_x = pad_x as i32;
    let right_x = (card_w.saturating_sub(pad_x)) as i32;
    let mut cur_y = pad_y as i32;

    // Minimal header (shared across all active tiers)
    canvas.draw_text(left_x, cur_y, &content.header_fps, scale, accent);
    let ms_x = left_x + measure_text_px(&content.header_fps, scale) as i32 + (10 * scale) as i32;
    canvas.draw_text(ms_x, cur_y, &content.header_ms, scale, value_color);
    cur_y += header_h as i32;

    if level != PerfOverlayLevel::Minimal {
        cur_y += (2 * scale) as i32;
        if let Some(row) = &content.one_percent_low {
            canvas.draw_text(left_x, cur_y, row.key, scale, label_color);
            canvas.draw_text_right_aligned(right_x, cur_y, &row.value, scale, tone_color(row.tone));
            cur_y += line_h as i32;
        }

        // Frametime sparkline box
        let spark_w = (right_x - left_x).max(1);
        let spark_h_i = spark_h as i32;
        canvas.fill_rounded_rect(
            left_x,
            cur_y,
            spark_w,
            spark_h_i,
            (2 * scale) as i32,
            [16, 20, 28, 220],
        );

        let samples = history.samples_vec();
        let max_ms = samples
            .iter()
            .copied()
            .fold(33.33_f32, f32::max)
            .clamp(20.0, 120.0);
        let guide_color = [120, 132, 150, 75];
        for target_ms in [16.67_f32, 33.33_f32] {
            let t = (target_ms / max_ms).clamp(0.0, 1.0);
            let gy = cur_y + spark_h_i - 2 - (t * (spark_h_i - 4).max(1) as f32).round() as i32;
            canvas.fill_rect(left_x + 1, gy, (spark_w - 2).max(0), 1, guide_color);
        }
        if samples.len() >= 2 && spark_w >= 4 {
            let stroke = if history.latest_ms() > 33.33 {
                warn
            } else {
                accent
            };
            let step_x = (spark_w - 2) as f32 / (samples.len() - 1) as f32;
            let usable_h = (spark_h_i - 4).max(1) as f32;
            let mut prev: Option<(i32, i32)> = None;
            for (i, &ms) in samples.iter().enumerate() {
                let norm = (ms / max_ms).clamp(0.0, 1.0);
                let px = left_x + 1 + ((i as f32) * step_x).round() as i32;
                let py = cur_y + spark_h_i - 2 - (norm * usable_h).round() as i32;
                if let Some((px0, py0)) = prev {
                    canvas.draw_line(px0, py0, px, py, scale.min(2) as i32, stroke);
                }
                prev = Some((px, py));
            }
        }
        // Subtle 1px sparkline border
        let sp_border = [90, 100, 120, 100];
        canvas.fill_rect(left_x, cur_y, spark_w, 1, sp_border);
        canvas.fill_rect(left_x, cur_y + spark_h_i - 1, spark_w, 1, sp_border);
        canvas.fill_rect(left_x, cur_y, 1, spark_h_i, sp_border);
        canvas.fill_rect(left_x + spark_w - 1, cur_y, 1, spark_h_i, sp_border);

        cur_y += spark_h_i + (4 * scale) as i32;

        for row in &content.detailed_rows {
            canvas.draw_text(left_x, cur_y, row.key, scale, label_color);
            canvas.draw_text_right_aligned(right_x, cur_y, &row.value, scale, tone_color(row.tone));
            cur_y += line_h as i32;
        }
    }

    if level == PerfOverlayLevel::Developer {
        cur_y += (2 * scale) as i32;
        canvas.fill_rect(left_x, cur_y, (right_x - left_x).max(0), 1, border);
        cur_y += (4 * scale) as i32;
        canvas.draw_text(left_x, cur_y, "DEVELOPER", scale, label_color);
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
/// Mirrors `overlay::render_compilation_pill`: dark-slate translucent card, `"Compiling shaders…"`
/// headline, optional rolling rate suffix while active, burst-gated detail lines (`in_burst > 0`),
/// smooth moving indeterminate sweep bar, and `fade_alpha`.
///
/// Returns `None` when `fade_alpha <= 0.0` (or non-finite) or the swapchain surface is empty.
#[must_use]
pub(crate) fn rasterize_compilation_pill_layer(
    palette: &ThemePalette,
    pill: &CompilationPillState,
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

    let scale = overlay_pixel_scale(surface_w, surface_h);
    let pad_x = 10 * scale;
    let pad_y = 6 * scale;
    let margin = 12 * scale;
    let line_h = (GLYPH_H + 3) * scale;
    let dot_d = 6 * scale;
    let dot_gap = 5 * scale;
    let bar_h = (3 * scale).max(2);
    let bar_gap = 4 * scale;

    let headline = "Compiling shaders…";
    let rate_suffix = if pill.active {
        format_pill_rate_suffix(pill.psos_per_sec)
    } else {
        None
    };
    let details = compilation_pill_detail_lines(
        pill.psos_prepared_in_burst,
        pill.psos_prepared_total,
        pill.created_in_burst,
        pill.total_created,
    );

    let mut header_w = dot_d + dot_gap + measure_text_px(headline, scale);
    if let Some(ref rate) = rate_suffix {
        header_w += 6 * scale + measure_text_px(rate, scale);
    }
    let mut inner_w = header_w.max(200 * scale);
    for line in &details {
        inner_w = inner_w.max(measure_text_px(line, scale));
    }

    let inner_h = line_h + (details.len() as u32) * line_h + bar_gap + bar_h;
    let desired_w = inner_w + pad_x * 2;
    let desired_h = inner_h + pad_y * 2;

    // Anchor bottom-left with margin, clamped inside tiny viewports.
    let pos_x = margin.min(surface_w.saturating_sub(1));
    let max_w = surface_w.saturating_sub(pos_x).max(1);
    let card_w = desired_w.min(max_w);
    let card_h = desired_h.min(surface_h.max(1));
    let pos_y = surface_h.saturating_sub(card_h.saturating_add(margin));

    let fill = [12, 16, 22, 208];
    let border = rgb_a(palette.accent, 255);
    let headline_color = [238, 243, 248, 255];
    let detail_color = [156, 168, 186, 255];
    let bar_track = [156, 168, 186, 48];
    let bar_fill = rgb_a(palette.accent, 255);
    let pulse = 0.55 + 0.45 * (0.5 + 0.5 * (time_secs * 5.0).sin()) as f32;
    let dot_alpha = (255.0 * pulse).round().clamp(0.0, 255.0) as u8;
    let dot_color = rgb_a(palette.accent_bright, dot_alpha);
    let rate_color = rgb_a(palette.accent_bright, 255);

    let mut canvas = RgbaCanvas::new(card_w, card_h);
    canvas.fill_rounded_card(5 * scale, scale.min(2), fill, border);

    let left_x = pad_x as i32;
    let mut cur_y = pad_y as i32;

    // Pulsing accent dot + headline + optional rate suffix
    let dot_r = ((dot_d as i32) / 2).max(1);
    let dot_cx = left_x + dot_r;
    let dot_cy = cur_y + ((GLYPH_H * scale) as i32) / 2;
    canvas.fill_circle(dot_cx, dot_cy, dot_r, dot_color);

    let text_x = left_x + (dot_d + dot_gap) as i32;
    canvas.draw_text(text_x, cur_y, headline, scale, headline_color);
    if let Some(ref rate) = rate_suffix {
        let rate_x = text_x + measure_text_px(headline, scale) as i32 + (6 * scale) as i32;
        canvas.draw_text(rate_x, cur_y, rate, scale, rate_color);
    }
    cur_y += line_h as i32;

    for line in &details {
        canvas.draw_text(left_x, cur_y, line, scale, detail_color);
        cur_y += line_h as i32;
    }

    // Indeterminate sweeping progress bar
    cur_y += bar_gap as i32;
    let bar_w = (card_w.saturating_sub(pad_x * 2)).max(1) as i32;
    let bar_r = ((bar_h as i32) / 2).max(1);
    canvas.fill_rounded_rect(left_x, cur_y, bar_w, bar_h as i32, bar_r, bar_track);
    let (s, e) = indeterminate_sweep_span(time_secs, 0.34);
    let fill_x0 = (bar_w as f32 * s.clamp(0.0, 1.0)).round() as i32;
    let fill_x1 = (bar_w as f32 * e.clamp(s.clamp(0.0, 1.0), 1.0)).round() as i32;
    let fill_w = (fill_x1 - fill_x0).max(1).min(bar_w - fill_x0);
    if fill_w > 0 {
        canvas.fill_rounded_rect(
            left_x + fill_x0,
            cur_y,
            fill_w,
            bar_h as i32,
            bar_r,
            bar_fill,
        );
    }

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
    fade_alpha_u8: u8,
    sweep_step: u32,
}

fn palette_signature(palette: &ThemePalette) -> (u32, u32) {
    let pack = |c: Color32| u32::from_le_bytes([c.r(), c.g(), c.b(), c.a()]);
    (
        pack(palette.accent) ^ pack(palette.accent_bright).rotate_left(13),
        pack(palette.border_subtle),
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
            let key = PillCacheKey {
                surface: (surface_w, surface_h),
                palette_sig: pal_sig,
                created_in_burst: pill_state.created_in_burst,
                total_created: pill_state.total_created,
                psos_prepared_in_burst: pill_state.psos_prepared_in_burst,
                psos_prepared_total: pill_state.psos_prepared_total,
                active: pill_state.active,
                rate_tenths,
                fade_alpha_u8: (pill_state.fade_alpha.clamp(0.0, 1.0) * 255.0).round() as u8,
                sweep_step,
            };
            let structural_change = self.pill_key.as_ref().is_none_or(|prev| {
                prev.surface != key.surface
                    || prev.palette_sig != key.palette_sig
                    || prev.created_in_burst != key.created_in_burst
                    || prev.psos_prepared_in_burst != key.psos_prepared_in_burst
            });
            let throttle_due = self
                .last_pill_raster_at
                .is_none_or(|t| now.saturating_duration_since(t) >= PILL_UPDATE_INTERVAL);
            let content_changed = self.pill_key.as_ref() != Some(&key);
            if self.pill_cache.is_none() || structural_change || (content_changed && throttle_due) {
                let generation = self.alloc_generation();
                self.pill_cache = rasterize_compilation_pill_layer(
                    palette, pill_state, time_secs, surface_w, surface_h, generation,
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

            let p = rasterize_compilation_pill_layer(&palette, &pill, 1.25, w, h, 2)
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
            rasterize_compilation_pill_layer(&palette, &sample_pill(0.0), 0.5, 1920, 1080, 1)
                .is_none()
        );
        assert!(
            rasterize_compilation_pill_layer(&palette, &sample_pill(-0.2), 0.5, 1920, 1080, 1)
                .is_none()
        );
        assert!(
            rasterize_compilation_pill_layer(&palette, &sample_pill(f32::NAN), 0.5, 1920, 1080, 1)
                .is_none()
        );

        let full =
            rasterize_compilation_pill_layer(&palette, &sample_pill(1.0), 0.5, 1920, 1080, 1)
                .expect("full pill");
        let half =
            rasterize_compilation_pill_layer(&palette, &sample_pill(0.5), 0.5, 1920, 1080, 2)
                .expect("half pill");
        let moved =
            rasterize_compilation_pill_layer(&palette, &sample_pill(1.0), 1.5, 1920, 1080, 3)
                .expect("swept pill");

        let max_alpha =
            |l: &NativeOverlayLayer| l.rgba8.chunks_exact(4).map(|p| p[3]).max().unwrap_or(0);
        assert!(max_alpha(&full) >= 200);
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
            rasterize_compilation_pill_layer(&palette, &bare, 0.5, 1920, 1080, 4).expect("bare");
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
}
