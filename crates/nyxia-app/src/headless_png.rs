//! Deterministic pure-Rust software rasterizer and RGBA PNG encoder for `egui`.
//!
//! Renders [`NyxiaApp::render_ui`] via [`egui::Context::run_pass`] ->
//! [`egui::Context::tessellate`] -> barycentric triangle rasterizer + texture
//! sampling + scissor clipping + premultiplied alpha-over blending -> RGBA PNG.
//! Zero X11/OpenGL/display dependencies, ensuring bit-exact golden regression
//! outputs across Windows and headless Ubuntu 24.04 CI.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use anyhow::{Context as _, Result};
use egui::epaint::{ClippedPrimitive, ImageData, Primitive, Vertex};
use egui::{
    Context, Pos2, RawInput, Rect, TextureFilter, TextureId, TextureOptions, TextureWrapMode, Vec2,
};

use crate::theme::ThemeId;
use crate::ui::{NyxiaApp, Tab};

/// Fixed showcase PNG width in pixels.
pub const SHOWCASE_WIDTH: usize = 1120;
/// Fixed showcase PNG height in pixels.
pub const SHOWCASE_HEIGHT: usize = 680;

struct TextureBuffer {
    width: usize,
    height: usize,
    pixels: Vec<[u8; 4]>,
    options: TextureOptions,
}

impl TextureBuffer {
    fn from_image_data(image: &ImageData, options: TextureOptions) -> Self {
        match image {
            ImageData::Color(color_img) => Self {
                width: color_img.width(),
                height: color_img.height(),
                pixels: color_img.pixels().iter().map(|c| c.to_array()).collect(),
                options,
            },
        }
    }

    fn apply_sub_image(&mut self, pos: [usize; 2], image: &ImageData, options: TextureOptions) {
        self.options = options;
        let ImageData::Color(color_img) = image;
        let src_w = color_img.width();
        let src_h = color_img.height();
        let src_pixels = color_img.pixels();
        for sy in 0..src_h {
            let dy = pos[1] + sy;
            if dy >= self.height {
                break;
            }
            for sx in 0..src_w {
                let dx = pos[0] + sx;
                if dx >= self.width {
                    break;
                }
                self.pixels[dy * self.width + dx] = src_pixels[sy * src_w + sx].to_array();
            }
        }
    }

    fn sample(&self, u: f32, v: f32) -> [f32; 4] {
        if self.width == 0 || self.height == 0 {
            return [1.0, 1.0, 1.0, 1.0];
        }
        let u = wrap_coord(u, self.options.wrap_mode);
        let v = wrap_coord(v, self.options.wrap_mode);

        if self.options.magnification == TextureFilter::Nearest
            && self.options.minification == TextureFilter::Nearest
        {
            let tx = ((u * self.width as f32).floor() as isize).clamp(0, (self.width - 1) as isize)
                as usize;
            let ty = ((v * self.height as f32).floor() as isize)
                .clamp(0, (self.height - 1) as isize) as usize;
            return to_norm(self.pixels[ty * self.width + tx]);
        }

        let fx = u * self.width as f32 - 0.5;
        let fy = v * self.height as f32 - 0.5;
        let x0 = fx.floor() as isize;
        let y0 = fy.floor() as isize;
        let wx = fx - x0 as f32;
        let wy = fy - y0 as f32;

        let cx0 = x0.clamp(0, (self.width - 1) as isize) as usize;
        let cx1 = (x0 + 1).clamp(0, (self.width - 1) as isize) as usize;
        let cy0 = y0.clamp(0, (self.height - 1) as isize) as usize;
        let cy1 = (y0 + 1).clamp(0, (self.height - 1) as isize) as usize;

        let p00 = to_norm(self.pixels[cy0 * self.width + cx0]);
        let p10 = to_norm(self.pixels[cy0 * self.width + cx1]);
        let p01 = to_norm(self.pixels[cy1 * self.width + cx0]);
        let p11 = to_norm(self.pixels[cy1 * self.width + cx1]);

        let mut out = [0.0f32; 4];
        for i in 0..4 {
            let top = p00[i] + (p10[i] - p00[i]) * wx;
            let bot = p01[i] + (p11[i] - p01[i]) * wx;
            out[i] = top + (bot - top) * wy;
        }
        out
    }
}

fn wrap_coord(t: f32, mode: TextureWrapMode) -> f32 {
    match mode {
        TextureWrapMode::ClampToEdge => t.clamp(0.0, 1.0),
        TextureWrapMode::Repeat => t.rem_euclid(1.0),
        TextureWrapMode::MirroredRepeat => {
            let m = t.rem_euclid(2.0);
            if m > 1.0 { 2.0 - m } else { m }
        }
    }
}

#[inline]
fn to_norm(px: [u8; 4]) -> [f32; 4] {
    [
        px[0] as f32 / 255.0,
        px[1] as f32 / 255.0,
        px[2] as f32 / 255.0,
        px[3] as f32 / 255.0,
    ]
}

#[inline]
fn edge_fn(a: Pos2, b: Pos2, p: Pos2) -> f32 {
    (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x)
}

#[inline]
fn is_top_left(a: Pos2, b: Pos2) -> bool {
    (a.y == b.y && b.x > a.x) || (b.y < a.y)
}

/// Render all four deterministic showcase PNGs into `output_dir`.
pub fn dump_showcase_pngs(output_dir: &Path) -> Result<()> {
    fs::create_dir_all(output_dir)
        .with_context(|| format!("failed to create {}", output_dir.display()))?;

    let views = [
        ("ui_library.png", Tab::Library, ThemeId::EmeraldDark),
        ("ui_library_light.png", Tab::Library, ThemeId::EmeraldLight),
        ("ui_packer.png", Tab::Packer, ThemeId::EmeraldDark),
        ("ui_settings.png", Tab::Settings, ThemeId::EmeraldDark),
    ];

    for (filename, tab, theme_id) in views {
        let rgba = render_showcase_rgba(tab, theme_id, SHOWCASE_WIDTH, SHOWCASE_HEIGHT);
        let png = encode_rgba_png(SHOWCASE_WIDTH, SHOWCASE_HEIGHT, &rgba)?;
        let out_path = output_dir.join(filename);
        fs::write(&out_path, png)
            .with_context(|| format!("failed to write {}", out_path.display()))?;
        println!(
            "wrote {} ({SHOWCASE_WIDTH}x{SHOWCASE_HEIGHT})",
            out_path.display()
        );
    }
    Ok(())
}

/// Render a deterministic showcase tab + theme into a tight `width * height * 4` RGBA buffer.
#[must_use]
pub fn render_showcase_rgba(tab: Tab, theme_id: ThemeId, width: usize, height: usize) -> Vec<u8> {
    let mut app = NyxiaApp::new_showcase(tab, theme_id);
    render_app_rgba(&mut app, width, height)
}

fn render_app_rgba(app: &mut NyxiaApp, width: usize, height: usize) -> Vec<u8> {
    let bg = app.palette().bg_canvas.to_array();
    render_egui_closure_rgba(width, height, bg, 0.0, |c| app.render_ui(c))
}

/// Deterministically render an arbitrary `egui` UI closure into a tight `width * height * 4` RGBA8
/// buffer using the pure-Rust software rasterizer (shared by showcase goldens and visual tests).
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn render_egui_closure_rgba(
    width: usize,
    height: usize,
    bg: [u8; 4],
    time_secs: f64,
    mut render: impl FnMut(&Context),
) -> Vec<u8> {
    let ctx = Context::default();
    let mut textures: HashMap<TextureId, TextureBuffer> = HashMap::new();
    let pixels_per_point = 1.0f32;

    let mut final_primitives: Vec<ClippedPrimitive> = Vec::new();
    // Run 3 passes so panel widths, grids, and font atlas stabilize identically.
    for _pass in 0..3 {
        let raw_input = RawInput {
            screen_rect: Some(Rect::from_min_size(
                Pos2::ZERO,
                Vec2::new(width as f32, height as f32),
            )),
            time: Some(time_secs),
            predicted_dt: 1.0 / 60.0,
            focused: true,
            ..Default::default()
        };

        let mut full_output = ctx.run_pass(raw_input, |c| render(c));
        for (id, deltas) in &full_output.textures_delta.set {
            for delta in deltas {
                if let Some(pos) = delta.pos {
                    if let Some(buf) = textures.get_mut(id) {
                        buf.apply_sub_image(pos, &delta.image, delta.options);
                    }
                } else {
                    textures.insert(
                        *id,
                        TextureBuffer::from_image_data(&delta.image, delta.options),
                    );
                }
            }
        }
        for id in &full_output.textures_delta.free {
            textures.remove(id);
        }
        full_output.textures_delta.clear();

        final_primitives = ctx.tessellate(full_output.shapes, pixels_per_point);
    }

    rasterize_primitives(
        width,
        height,
        pixels_per_point,
        bg,
        &final_primitives,
        &textures,
    )
}

/// Alpha-composite straight-alpha [`nyxia_d3d12::NativeOverlayLayer`] subrects over a solid
/// opaque backdrop into a `width * height * 4` RGBA8 buffer for visual snapshot verification.
#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn composite_native_layers_rgba(
    width: usize,
    height: usize,
    backdrop: [u8; 4],
    layers: &[nyxia_d3d12::NativeOverlayLayer],
) -> Vec<u8> {
    let mut out = vec![0u8; width * height * 4];
    for px in out.chunks_exact_mut(4) {
        px.copy_from_slice(&backdrop);
    }
    for layer in layers {
        let Some(expected_len) = (layer.width as usize)
            .checked_mul(layer.height as usize)
            .and_then(|n| n.checked_mul(4))
        else {
            continue;
        };
        if layer.rgba8.len() < expected_len {
            continue;
        }
        for sy in 0..layer.height {
            let Ok(sy_i32) = i32::try_from(sy) else {
                break;
            };
            let Some(dy) = layer.y.checked_add(sy_i32) else {
                continue;
            };
            if dy < 0 || dy >= height as i32 {
                continue;
            }
            for sx in 0..layer.width {
                let Ok(sx_i32) = i32::try_from(sx) else {
                    break;
                };
                let Some(dx) = layer.x.checked_add(sx_i32) else {
                    continue;
                };
                if dx < 0 || dx >= width as i32 {
                    continue;
                }
                let src_off = ((sy as usize) * (layer.width as usize) + (sx as usize)) * 4;
                let sa = f32::from(layer.rgba8[src_off + 3]) / 255.0;
                if sa <= 0.0 {
                    continue;
                }
                let dst_off = ((dy as usize) * width + (dx as usize)) * 4;
                let inv = 1.0 - sa;
                for c in 0..3 {
                    let s = f32::from(layer.rgba8[src_off + c]);
                    let d = f32::from(out[dst_off + c]);
                    out[dst_off + c] = (s * sa + d * inv).round().clamp(0.0, 255.0) as u8;
                }
                out[dst_off + 3] = 255;
            }
        }
    }
    out
}

fn rasterize_primitives(
    width: usize,
    height: usize,
    ppp: f32,
    bg: [u8; 4],
    primitives: &[ClippedPrimitive],
    textures: &HashMap<TextureId, TextureBuffer>,
) -> Vec<u8> {
    let mut fb = vec![bg; width * height];

    for ClippedPrimitive {
        clip_rect,
        primitive,
    } in primitives
    {
        let clip_min_x = (clip_rect.min.x * ppp).floor().max(0.0) as isize;
        let clip_min_y = (clip_rect.min.y * ppp).floor().max(0.0) as isize;
        let clip_max_x = (clip_rect.max.x * ppp).ceil().min(width as f32) as isize;
        let clip_max_y = (clip_rect.max.y * ppp).ceil().min(height as f32) as isize;
        if clip_min_x >= clip_max_x || clip_min_y >= clip_max_y {
            continue;
        }

        let Primitive::Mesh(mesh) = primitive else {
            continue;
        };
        let tex = textures.get(&mesh.texture_id);

        for tri in mesh.indices.chunks_exact(3) {
            let mut v0 = mesh.vertices[tri[0] as usize];
            let mut v1 = mesh.vertices[tri[1] as usize];
            let mut v2 = mesh.vertices[tri[2] as usize];
            v0.pos = Pos2::new(v0.pos.x * ppp, v0.pos.y * ppp);
            v1.pos = Pos2::new(v1.pos.x * ppp, v1.pos.y * ppp);
            v2.pos = Pos2::new(v2.pos.x * ppp, v2.pos.y * ppp);

            rasterize_triangle(
                &mut fb,
                width,
                [clip_min_x, clip_min_y, clip_max_x, clip_max_y],
                v0,
                v1,
                v2,
                tex,
            );
        }
    }

    let mut rgba = Vec::with_capacity(width * height * 4);
    for px in fb {
        rgba.extend_from_slice(&px);
    }
    rgba
}

fn rasterize_triangle(
    fb: &mut [[u8; 4]],
    width: usize,
    clip: [isize; 4],
    v0: Vertex,
    mut v1: Vertex,
    mut v2: Vertex,
    tex: Option<&TextureBuffer>,
) {
    let mut area = edge_fn(v0.pos, v1.pos, v2.pos);
    if area.abs() < 1e-6 {
        return;
    }
    if area < 0.0 {
        std::mem::swap(&mut v1, &mut v2);
        area = -area;
    }
    let inv_area = 1.0 / area;

    let min_x = v0
        .pos
        .x
        .min(v1.pos.x)
        .min(v2.pos.x)
        .floor()
        .max(clip[0] as f32) as isize;
    let min_y = v0
        .pos
        .y
        .min(v1.pos.y)
        .min(v2.pos.y)
        .floor()
        .max(clip[1] as f32) as isize;
    let max_x = v0
        .pos
        .x
        .max(v1.pos.x)
        .max(v2.pos.x)
        .ceil()
        .min(clip[2] as f32) as isize;
    let max_y = v0
        .pos
        .y
        .max(v1.pos.y)
        .max(v2.pos.y)
        .ceil()
        .min(clip[3] as f32) as isize;

    if min_x >= max_x || min_y >= max_y {
        return;
    }

    let tl0 = is_top_left(v1.pos, v2.pos);
    let tl1 = is_top_left(v2.pos, v0.pos);
    let tl2 = is_top_left(v0.pos, v1.pos);

    let c0 = to_norm(v0.color.to_array());
    let c1 = to_norm(v1.color.to_array());
    let c2 = to_norm(v2.color.to_array());

    for y in min_y..max_y {
        let py = y as f32 + 0.5;
        let row_off = (y as usize) * width;
        for x in min_x..max_x {
            let px = x as f32 + 0.5;
            let p = Pos2::new(px, py);

            let e0 = edge_fn(v1.pos, v2.pos, p);
            let e1 = edge_fn(v2.pos, v0.pos, p);
            let e2 = edge_fn(v0.pos, v1.pos, p);

            if (e0 < 0.0 || (e0 == 0.0 && !tl0))
                || (e1 < 0.0 || (e1 == 0.0 && !tl1))
                || (e2 < 0.0 || (e2 == 0.0 && !tl2))
            {
                continue;
            }

            let w0 = e0 * inv_area;
            let w1 = e1 * inv_area;
            let w2 = e2 * inv_area;

            let vc = [
                w0 * c0[0] + w1 * c1[0] + w2 * c2[0],
                w0 * c0[1] + w1 * c1[1] + w2 * c2[1],
                w0 * c0[2] + w1 * c1[2] + w2 * c2[2],
                w0 * c0[3] + w1 * c1[3] + w2 * c2[3],
            ];

            let tc = if let Some(t) = tex {
                let u = w0 * v0.uv.x + w1 * v1.uv.x + w2 * v2.uv.x;
                let v = w0 * v0.uv.y + w1 * v1.uv.y + w2 * v2.uv.y;
                t.sample(u, v)
            } else {
                [1.0, 1.0, 1.0, 1.0]
            };

            // Multiply in sRGBA gamma space, matching egui_glow fragment shader.
            let sr = vc[0] * tc[0];
            let sg = vc[1] * tc[1];
            let sb = vc[2] * tc[2];
            let sa = vc[3] * tc[3];
            if sa <= 0.0 && sr <= 0.0 && sg <= 0.0 && sb <= 0.0 {
                continue;
            }

            let dst = &mut fb[row_off + x as usize];
            let inv_sa = (1.0 - sa).max(0.0);
            let dr = dst[0] as f32 / 255.0;
            let dg = dst[1] as f32 / 255.0;
            let db = dst[2] as f32 / 255.0;
            let da = dst[3] as f32 / 255.0;

            dst[0] = ((sr + dr * inv_sa).clamp(0.0, 1.0) * 255.0).round() as u8;
            dst[1] = ((sg + dg * inv_sa).clamp(0.0, 1.0) * 255.0).round() as u8;
            dst[2] = ((sb + db * inv_sa).clamp(0.0, 1.0) * 255.0).round() as u8;
            dst[3] = ((sa + da * inv_sa).clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    }
}

/// Pure-Rust 8-bit RGBA PNG encoder using stored DEFLATE blocks (no external deps).
pub fn encode_rgba_png(width: usize, height: usize, rgba: &[u8]) -> Result<Vec<u8>> {
    anyhow::ensure!(
        rgba.len() == width * height * 4,
        "RGBA length mismatch: got {}, expected {}",
        rgba.len(),
        width * height * 4
    );

    let stride = width * 4;
    let mut raw = Vec::with_capacity((stride + 1) * height);
    for y in 0..height {
        raw.push(0); // Filter type 0 (None)
        raw.extend_from_slice(&rgba[y * stride..(y + 1) * stride]);
    }

    // Zlib stream: CMF=0x78, FLG=0x01 + stored DEFLATE blocks + Adler-32.
    let mut zlib = Vec::with_capacity(raw.len() + 64);
    zlib.push(0x78);
    zlib.push(0x01);
    let mut offset = 0usize;
    while offset < raw.len() {
        let end = (offset + 65535).min(raw.len());
        let chunk = &raw[offset..end];
        offset = end;
        let bfinal = u8::from(offset == raw.len());
        let len = chunk.len() as u16;
        zlib.push(bfinal);
        zlib.extend_from_slice(&len.to_le_bytes());
        zlib.extend_from_slice(&(!len).to_le_bytes());
        zlib.extend_from_slice(chunk);
    }
    zlib.extend_from_slice(&adler32(&raw).to_be_bytes());

    let mut out = Vec::with_capacity(zlib.len() + 64);
    out.extend_from_slice(b"\x89PNG\r\n\x1a\n");

    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&(width as u32).to_be_bytes());
    ihdr.extend_from_slice(&(height as u32).to_be_bytes());
    ihdr.extend_from_slice(&[8, 6, 0, 0, 0]); // 8-bit RGBA, non-interlaced
    push_png_chunk(&mut out, b"IHDR", &ihdr);
    push_png_chunk(&mut out, b"IDAT", &zlib);
    push_png_chunk(&mut out, b"IEND", b"");
    Ok(out)
}

fn push_png_chunk(out: &mut Vec<u8>, tag: &[u8; 4], payload: &[u8]) {
    out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    out.extend_from_slice(tag);
    out.extend_from_slice(payload);
    let crc = crc32_ieee(tag, payload);
    out.extend_from_slice(&crc.to_be_bytes());
}

fn crc32_ieee(tag: &[u8; 4], payload: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in tag.iter().chain(payload.iter()) {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

fn adler32(data: &[u8]) -> u32 {
    const MOD: u32 = 65521;
    let mut a = 1u32;
    let mut b = 0u32;
    for &byte in data {
        a = (a + byte as u32) % MOD;
        b = (b + a) % MOD;
    }
    (b << 16) | a
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_all_four_showcase_views_non_blank_and_deterministic() {
        let views = [
            (Tab::Library, ThemeId::EmeraldDark),
            (Tab::Library, ThemeId::EmeraldLight),
            (Tab::Packer, ThemeId::EmeraldDark),
            (Tab::Settings, ThemeId::EmeraldDark),
        ];
        for (tab, theme_id) in views {
            let img_a = render_showcase_rgba(tab, theme_id, SHOWCASE_WIDTH, SHOWCASE_HEIGHT);
            let img_b = render_showcase_rgba(tab, theme_id, SHOWCASE_WIDTH, SHOWCASE_HEIGHT);
            assert_eq!(img_a.len(), SHOWCASE_WIDTH * SHOWCASE_HEIGHT * 4);
            assert_eq!(
                img_a, img_b,
                "headless render for {tab:?}/{theme_id:?} must be deterministic"
            );

            let bg = theme_id.palette().bg_canvas.to_array();
            let mut non_bg_pixels = 0usize;
            let mut emerald_pixels = 0usize;
            let mut luma_sum = 0u64;
            for px in img_a.chunks_exact(4) {
                assert_eq!(px[3], 255, "framebuffer must remain opaque");
                if px != bg {
                    non_bg_pixels += 1;
                }
                if px[1] > px[0].saturating_add(25) && px[1] > 90 {
                    emerald_pixels += 1;
                }
                luma_sum += (u64::from(px[0]) + u64::from(px[1]) + u64::from(px[2])) / 3;
            }
            let mean_luma = luma_sum as f64 / (SHOWCASE_WIDTH * SHOWCASE_HEIGHT) as f64;
            if theme_id.is_dark() {
                assert!(
                    mean_luma < 80.0,
                    "dark theme {tab:?} mean luma unexpectedly bright: {mean_luma:.1}"
                );
            } else {
                assert!(
                    mean_luma > 180.0,
                    "light theme {tab:?} mean luma unexpectedly dark: {mean_luma:.1}"
                );
            }
            assert!(
                non_bg_pixels > 50_000,
                "{tab:?}/{theme_id:?} rendered too few non-background pixels ({non_bg_pixels})"
            );
            assert!(
                emerald_pixels > 1_500,
                "{tab:?}/{theme_id:?} missing emerald UI accents ({emerald_pixels})"
            );
        }
    }

    #[test]
    fn png_encoder_produces_valid_ihdr_and_iend() {
        let rgba = vec![
            16u8, 185, 129, 255, 7, 11, 10, 255, 241, 245, 249, 255, 52, 211, 153, 255,
        ];
        let png = encode_rgba_png(2, 2, &rgba).expect("encode 2x2 png");
        assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));
        assert_eq!(&png[12..16], b"IHDR");
        assert_eq!(&png[png.len() - 8..png.len() - 4], b"IEND");
    }

    #[test]
    fn non_emerald_themes_render_zero_emerald_leak_pixels_in_library_and_packer() {
        for theme_id in [ThemeId::AmberDark, ThemeId::BlueDark, ThemeId::MonoDark] {
            for tab in [Tab::Library, Tab::Packer] {
                let rgba = render_showcase_rgba(tab, theme_id, SHOWCASE_WIDTH, SHOWCASE_HEIGHT);
                let leaked = rgba
                    .chunks_exact(4)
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
    }

    #[test]
    fn grid_view_renders_deterministically_without_emerald_leak_in_amber_dark() {
        let mut app_a = NyxiaApp::new_showcase(Tab::Library, ThemeId::AmberDark);
        app_a.config.library_view = crate::config::LibraryViewMode::Grid;
        let a = render_app_rgba(&mut app_a, SHOWCASE_WIDTH, SHOWCASE_HEIGHT);

        let mut app_b = NyxiaApp::new_showcase(Tab::Library, ThemeId::AmberDark);
        app_b.config.library_view = crate::config::LibraryViewMode::Grid;
        let b = render_app_rgba(&mut app_b, SHOWCASE_WIDTH, SHOWCASE_HEIGHT);
        assert_eq!(a, b);
        let leaked = a
            .chunks_exact(4)
            .filter(|px| {
                px[1] > px[0].saturating_add(25) && px[1] > px[2].saturating_add(15) && px[1] > 90
            })
            .count();
        assert_eq!(leaked, 0, "AmberDark grid view leaked green pixels");
    }
}
