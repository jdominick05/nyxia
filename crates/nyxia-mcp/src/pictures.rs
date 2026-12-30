//! Read-only PNG discovery, mean-brightness calculation, and optional scaling
//! for MCP `image` content blocks.

use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{Cursor, ErrorKind, Read};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use image::imageops::FilterType;
use image::{DynamicImage, ImageFormat, ImageReader, Limits};
use serde::Serialize;

use crate::base64;
use crate::sandbox::RunsRoot;

/// Maximum PNG file size read into memory (64 MiB).
const MAX_PNG_FILE_BYTES: u64 = 64 * 1024 * 1024;
/// Maximum decoded pixel dimensions accepted.
const MAX_IMAGE_DIM: u32 = 16_384;
/// Maximum decode buffer allocation (256 MiB).
const MAX_DECODE_ALLOC: u64 = 256 * 1024 * 1024;
/// Maximum directory walk depth inside a run folder (e.g. `frame_inspect/*.png`).
const MAX_WALK_DEPTH: usize = 4;
/// Standard 8-byte PNG file signature.
const PNG_SIGNATURE: &[u8; 8] = b"\x89PNG\r\n\x1a\n";
/// Signature (8) + IHDR length (4) + `IHDR` type (4) + width (4) + height (4).
const PNG_HEADER_BYTES: usize = 24;

/// Summary of one PNG picture found inside a run directory.
#[derive(Debug, Clone, Serialize)]
pub struct PictureInfo {
    /// Slash-separated path relative to the run directory.
    pub name: String,
    /// File size in bytes.
    pub bytes: u64,
    /// Image width in pixels, if decoded.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub width: Option<u32>,
    /// Image height in pixels, if decoded.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub height: Option<u32>,
    /// Mean perceptual brightness in `0.0..=255.0` (Rec. 709 luma).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mean_brightness: Option<f64>,
    /// Maximum RGB channel value across all pixels (`0..=255`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_rgb: Option<u8>,
    /// True when the image is effectively black (`mean_brightness < 1.0 && max_rgb <= 2`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub is_black: Option<bool>,
    /// Decode error when a PNG file is truncated or corrupt.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Decoded and optionally scaled PNG ready for an MCP `image` content block.
#[derive(Debug, Clone)]
pub struct EncodedPicture {
    pub name: String,
    pub original_width: u32,
    pub original_height: u32,
    pub width: u32,
    pub height: u32,
    pub scaled: bool,
    pub mean_brightness: f64,
    pub max_rgb: u8,
    pub is_black: bool,
    pub bytes: usize,
    pub base64_png: String,
}

/// Collect all `*.png` files inside `run_dir` (bounded walk depth, never
/// following symlinks outside `run_dir`, deduplicating canonical paths and
/// tracking visited directories), sorted lexicographically by relative name.
#[must_use]
pub fn discover_png_paths(root: &RunsRoot, run_dir: &Path) -> Vec<(String, PathBuf)> {
    let mut out = Vec::new();
    let mut visited_dirs = HashSet::new();
    let mut seen_files = HashSet::new();
    let start_dir = fs::canonicalize(run_dir).unwrap_or_else(|_| run_dir.to_path_buf());
    visited_dirs.insert(start_dir);
    walk_pngs(
        root.root_path(),
        run_dir,
        run_dir,
        0,
        &mut visited_dirs,
        &mut seen_files,
        &mut out,
    );
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out.dedup_by(|a, b| a.0 == b.0 || a.1 == b.1);
    out
}

/// Collect all `*.png` files inside `run_dir` sorted newest modified first,
/// breaking ties by descending relative path name.
#[must_use]
pub fn discover_png_paths_newest_first(root: &RunsRoot, run_dir: &Path) -> Vec<(String, PathBuf)> {
    let mut entries: Vec<(Option<SystemTime>, String, PathBuf)> = discover_png_paths(root, run_dir)
        .into_iter()
        .map(|(rel, path)| {
            let mtime = fs::metadata(&path).ok().and_then(|m| m.modified().ok());
            (mtime, rel, path)
        })
        .collect();
    entries.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
    entries
        .into_iter()
        .map(|(_, rel, path)| (rel, path))
        .collect()
}

fn walk_pngs(
    runs_root: &Path,
    run_dir: &Path,
    cur: &Path,
    depth: usize,
    visited_dirs: &mut HashSet<PathBuf>,
    seen_files: &mut HashSet<PathBuf>,
    out: &mut Vec<(String, PathBuf)>,
) {
    if depth > MAX_WALK_DEPTH {
        return;
    }
    let Ok(entries) = fs::read_dir(cur) else {
        return;
    };
    for entry in entries.flatten() {
        let Ok(canon) = fs::canonicalize(entry.path()) else {
            continue;
        };
        if !canon.starts_with(runs_root) || !canon.starts_with(run_dir) {
            continue;
        }
        if canon.is_dir() {
            if visited_dirs.insert(canon.clone()) {
                walk_pngs(
                    runs_root,
                    run_dir,
                    &canon,
                    depth + 1,
                    visited_dirs,
                    seen_files,
                    out,
                );
            }
        } else if canon.is_file()
            && canon
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("png"))
            && seen_files.insert(canon.clone())
            && let Some(rel) = RunsRoot::relative_display(run_dir, &canon)
        {
            out.push((rel, canon));
        }
    }
}

/// Inspect one PNG file by reading only its 24-byte signature + `IHDR` header
/// to extract dimensions without decoding pixel data.
#[must_use]
pub fn inspect_png_header(name: String, path: &Path) -> PictureInfo {
    let bytes_len = fs::metadata(path).map_or(0, |m| m.len());
    match read_png_header_dimensions(path) {
        Ok((width, height)) => PictureInfo {
            name,
            bytes: bytes_len,
            width: Some(width),
            height: Some(height),
            mean_brightness: None,
            max_rgb: None,
            is_black: None,
            error: None,
        },
        Err(err) => PictureInfo {
            name,
            bytes: bytes_len,
            width: None,
            height: None,
            mean_brightness: None,
            max_rgb: None,
            is_black: None,
            error: Some(err),
        },
    }
}

fn read_png_header_dimensions(path: &Path) -> Result<(u32, u32), String> {
    let mut file = File::open(path).map_err(|_| "failed to open picture file".to_owned())?;
    let mut hdr = [0u8; PNG_HEADER_BYTES];
    let mut filled = 0usize;
    while filled < PNG_HEADER_BYTES {
        match file.read(&mut hdr[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(err) if err.kind() == ErrorKind::Interrupted => continue,
            Err(_) => return Err("failed to read picture file".to_owned()),
        }
    }
    if filled == 0 {
        return Err("picture file is empty".to_owned());
    }
    if filled < PNG_HEADER_BYTES {
        return Err("PNG header is truncated".to_owned());
    }
    if &hdr[..8] != PNG_SIGNATURE {
        return Err("file is not a PNG image".to_owned());
    }
    let ihdr_len = u32::from_be_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]);
    if ihdr_len != 13 || &hdr[12..16] != b"IHDR" {
        return Err("PNG missing valid IHDR header".to_owned());
    }
    let width = u32::from_be_bytes([hdr[16], hdr[17], hdr[18], hdr[19]]);
    let height = u32::from_be_bytes([hdr[20], hdr[21], hdr[22], hdr[23]]);
    if width == 0 || height == 0 {
        return Err("PNG has zero dimensions".to_owned());
    }
    if width > MAX_IMAGE_DIM || height > MAX_IMAGE_DIM {
        return Err(format!(
            "PNG dimensions {width}x{height} exceed {MAX_IMAGE_DIM}x{MAX_IMAGE_DIM} safety limit"
        ));
    }
    Ok((width, height))
}

/// Inspect one PNG file to compute its dimensions, mean brightness, and
/// black-frame flag without failing on corrupt/truncated files.
#[must_use]
pub fn inspect_png(name: String, path: &Path) -> PictureInfo {
    let bytes_len = fs::metadata(path).map_or(0, |m| m.len());
    let raw = match read_capped(path, MAX_PNG_FILE_BYTES) {
        Ok(b) => b,
        Err(err) => {
            return PictureInfo {
                name,
                bytes: bytes_len,
                width: None,
                height: None,
                mean_brightness: None,
                max_rgb: None,
                is_black: None,
                error: Some(err),
            };
        }
    };
    match decode_png_bounded(&raw) {
        Ok(img) => {
            let (mean_brightness, max_rgb) = compute_brightness(&img);
            let is_black = mean_brightness < 1.0 && max_rgb <= 2;
            PictureInfo {
                name,
                bytes: raw.len() as u64,
                width: Some(img.width()),
                height: Some(img.height()),
                mean_brightness: Some((mean_brightness * 100.0).round() / 100.0),
                max_rgb: Some(max_rgb),
                is_black: Some(is_black),
                error: None,
            }
        }
        Err(err) => PictureInfo {
            name,
            bytes: raw.len() as u64,
            width: None,
            height: None,
            mean_brightness: None,
            max_rgb: None,
            is_black: None,
            error: Some(err),
        },
    }
}

/// Load a PNG file, optionally downscale it to fit within `max_width` x
/// `max_height` (aspect-preserving, never upscaling), and base64-encode it.
pub fn load_picture_for_mcp(
    name: String,
    path: &Path,
    max_width: Option<u32>,
    max_height: Option<u32>,
) -> Result<EncodedPicture, String> {
    let raw = read_capped(path, MAX_PNG_FILE_BYTES)?;
    let img = decode_png_bounded(&raw)?;
    let orig_w = img.width();
    let orig_h = img.height();
    let (mean_brightness, max_rgb) = compute_brightness(&img);
    let is_black = mean_brightness < 1.0 && max_rgb <= 2;

    let limit_w = max_width.unwrap_or(orig_w);
    let limit_h = max_height.unwrap_or(orig_h);
    if limit_w == 0 || limit_h == 0 {
        return Err("max_width and max_height must be at least 1".to_owned());
    }

    let (out_img, scaled, png_bytes) = if orig_w > limit_w || orig_h > limit_h {
        let resized = img.resize(limit_w, limit_h, FilterType::Triangle);
        let mut encoded = Vec::new();
        resized
            .write_to(&mut Cursor::new(&mut encoded), ImageFormat::Png)
            .map_err(|e| format!("failed to encode scaled PNG: {e}"))?;
        (resized, true, encoded)
    } else {
        (img, false, raw)
    };

    let base64_png = base64::encode(&png_bytes);
    Ok(EncodedPicture {
        name,
        original_width: orig_w,
        original_height: orig_h,
        width: out_img.width(),
        height: out_img.height(),
        scaled,
        mean_brightness: (mean_brightness * 100.0).round() / 100.0,
        max_rgb,
        is_black,
        bytes: png_bytes.len(),
        base64_png,
    })
}

fn read_capped(path: &Path, max_bytes: u64) -> Result<Vec<u8>, String> {
    let file = File::open(path).map_err(|_| "failed to open picture file".to_owned())?;
    let mut buf = Vec::new();
    file.take(max_bytes.saturating_add(1))
        .read_to_end(&mut buf)
        .map_err(|_| "failed to read picture file".to_owned())?;
    if buf.is_empty() {
        return Err("picture file is empty".to_owned());
    }
    if (buf.len() as u64) > max_bytes {
        return Err("picture file exceeds 64 MiB safety limit".to_owned());
    }
    Ok(buf)
}

fn decode_png_bounded(raw: &[u8]) -> Result<DynamicImage, String> {
    let mut reader = ImageReader::new(Cursor::new(raw))
        .with_guessed_format()
        .map_err(|e| format!("could not inspect picture format: {e}"))?;
    if reader.format() != Some(ImageFormat::Png) {
        return Err("file is not a PNG image".to_owned());
    }
    let mut limits = Limits::default();
    limits.max_image_width = Some(MAX_IMAGE_DIM);
    limits.max_image_height = Some(MAX_IMAGE_DIM);
    limits.max_alloc = Some(MAX_DECODE_ALLOC);
    reader.limits(limits);
    let img = reader
        .decode()
        .map_err(|e| format!("failed to decode PNG (truncated or corrupt): {e}"))?;
    if img.width() == 0 || img.height() == 0 {
        return Err("PNG has zero dimensions".to_owned());
    }
    Ok(img)
}

fn compute_brightness(img: &DynamicImage) -> (f64, u8) {
    let rgba = img.to_rgba8();
    let total_pixels = (rgba.width() as u64).saturating_mul(rgba.height() as u64);
    if total_pixels == 0 {
        return (0.0, 0);
    }
    let mut luma_sum = 0.0f64;
    let mut max_rgb = 0u8;
    for px in rgba.pixels() {
        let [r, g, b, _a] = px.0;
        let m = r.max(g).max(b);
        if m > max_rgb {
            max_rgb = m;
        }
        luma_sum += 0.2126 * f64::from(r) + 0.7152 * f64::from(g) + 0.0722 * f64::from(b);
    }
    (luma_sum / (total_pixels as f64), max_rgb)
}
