//! Cover artwork resolution, caching, online fetching, procedural fallback,
//! and native `NX` window/taskbar icon rasterization.

use std::collections::VecDeque;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use egui::{ColorImage, CornerRadius, FontId, IconData, Pos2, Rect, Stroke};
use image::imageops::FilterType;
use image::{ImageFormat, ImageReader, Limits};
use nyxia_vfs::{LooseDirVfs, SzvdReader, TitleVfs, VfsNodeKind};
use serde::Deserialize;

use crate::library::{EntryKind, LibraryEntry, encode_hex};
use crate::theme::ThemePalette;

/// Maximum raw image bytes read from `.szvd` / loose folders or HTTP responses.
const MAX_ART_BYTES: usize = 8 * 1024 * 1024;
/// Maximum thumbnail width in pixels after aspect-preserving resize.
const THUMB_MAX_W: u32 = 360;
/// Maximum thumbnail height in pixels after aspect-preserving resize.
const THUMB_MAX_H: u32 = 480;
/// Portable art cache folder name stored beside the executable.
const ART_CACHE_DIRNAME: &str = "art-cache";
/// Version suffix for `360x480` cached thumbnails so legacy `160x200` caches upgrade cleanly.
const ART_CACHE_VERSION_SUFFIX: &str = "_v2";

/// Decoded RGBA8 thumbnail ready to upload to `egui::Context::load_texture`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedArt {
    pub width: usize,
    pub height: usize,
    pub rgba: Vec<u8>,
}

impl DecodedArt {
    /// Convert this thumbnail into an [`egui::ColorImage`].
    #[must_use]
    pub fn to_color_image(&self) -> ColorImage {
        ColorImage::from_rgba_unmultiplied([self.width, self.height], &self.rgba)
    }
}

/// Resolve the portable `art-cache` directory right beside `current_exe()`.
#[must_use]
pub fn resolve_art_cache_dir() -> PathBuf {
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        return dir.join(ART_CACHE_DIRNAME);
    }
    std::env::current_dir().map_or_else(
        |_| PathBuf::from(ART_CACHE_DIRNAME),
        |cwd| cwd.join(ART_CACHE_DIRNAME),
    )
}

/// Stable cache key prefix for a [`LibraryEntry`].
#[must_use]
pub fn art_cache_key(entry: &LibraryEntry) -> String {
    if entry.kind != EntryKind::LooseDir
        && entry.root_hash_hex.len() >= 16
        && entry.root_hash_hex.bytes().all(|b| b.is_ascii_hexdigit())
    {
        entry.root_hash_hex[..16].to_string()
    } else {
        let hash = blake3::hash(entry.path.to_string_lossy().as_bytes());
        encode_hex(&hash.as_bytes()[..8])
    }
}

fn load_cached_art_with_suffix(cache_dir: &Path, key: &str, suffix: &str) -> Option<DecodedArt> {
    for ext in ["png", "jpg", "jpeg", "webp"] {
        let candidate = cache_dir.join(format!("{key}{suffix}.{ext}"));
        if candidate.is_file()
            && let Ok(bytes) = fs::read(&candidate)
            && bytes.len() <= MAX_ART_BYTES
            && let Ok(art) = decode_and_resize_cover(&bytes)
        {
            return Some(art);
        }
    }
    None
}

/// Save `art` as a PNG in `cache_dir/<key>_v2.png` using a unique temp file.
pub fn save_cached_art(cache_dir: &Path, key: &str, art: &DecodedArt) -> Result<PathBuf, String> {
    static TMP_SEQ: AtomicU64 = AtomicU64::new(1);
    fs::create_dir_all(cache_dir)
        .map_err(|e| format!("failed to create {}: {e}", cache_dir.display()))?;
    let dest = cache_dir.join(format!("{key}{ART_CACHE_VERSION_SUFFIX}.png"));
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = cache_dir.join(format!(
        "{key}{ART_CACHE_VERSION_SUFFIX}.{}.{seq}.png.tmp",
        std::process::id()
    ));
    let img = image::RgbaImage::from_raw(art.width as u32, art.height as u32, art.rgba.clone())
        .ok_or_else(|| "invalid RGBA buffer dimensions".to_string())?;
    let mut encoded = Vec::new();
    img.write_to(&mut std::io::Cursor::new(&mut encoded), ImageFormat::Png)
        .map_err(|e| format!("failed to encode cover PNG: {e}"))?;
    fs::write(&tmp, &encoded).map_err(|e| format!("failed to write {}: {e}", tmp.display()))?;
    if let Err(err) = fs::rename(&tmp, &dest) {
        let _ = fs::remove_file(&tmp);
        return Err(format!("failed to replace {}: {err}", dest.display()));
    }
    Ok(dest)
}

/// Clear all cached cover art files in `cache_dir`.
pub fn clear_art_cache(cache_dir: &Path) -> Result<usize, String> {
    if !cache_dir.exists() {
        return Ok(0);
    }
    let mut removed = 0usize;
    let entries = fs::read_dir(cache_dir)
        .map_err(|e| format!("failed to read {}: {e}", cache_dir.display()))?;
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_file() && fs::remove_file(&p).is_ok() {
            removed += 1;
        }
    }
    Ok(removed)
}

/// Decode `bytes` (PNG/JPEG/WebP) with strict dimension/memory caps and resize
/// cleanly within `360x480`.
pub fn decode_and_resize_cover(bytes: &[u8]) -> Result<DecodedArt, String> {
    const MAX_DIM: u32 = 8192;
    const MAX_ALLOC: u64 = 64 * 1024 * 1024;
    if bytes.is_empty() {
        return Err("empty image payload".to_string());
    }
    if bytes.len() > MAX_ART_BYTES {
        return Err("image payload exceeds 8 MiB limit".to_string());
    }
    let mut reader = ImageReader::new(std::io::Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| format!("cannot inspect image format: {e}"))?;
    let mut limits = Limits::default();
    limits.max_image_width = Some(MAX_DIM);
    limits.max_image_height = Some(MAX_DIM);
    limits.max_alloc = Some(MAX_ALLOC);
    reader.limits(limits);
    let img = reader
        .decode()
        .map_err(|e| format!("unsupported or oversized image: {e}"))?;
    let (w, h) = (img.width(), img.height());
    if w == 0 || h == 0 {
        return Err("zero-dimension image".to_string());
    }
    let resized = if w > THUMB_MAX_W || h > THUMB_MAX_H {
        img.resize(THUMB_MAX_W, THUMB_MAX_H, FilterType::CatmullRom)
    } else {
        img
    };
    let rgba = resized.to_rgba8();
    Ok(DecodedArt {
        width: rgba.width() as usize,
        height: rgba.height() as usize,
        rgba: rgba.into_raw(),
    })
}

/// Decode an image chosen by the user via native file picker and store it in `cache_dir`.
pub fn set_custom_art_from_file(
    cache_dir: &Path,
    entry: &LibraryEntry,
    image_path: &Path,
) -> Result<DecodedArt, String> {
    let meta = fs::metadata(image_path)
        .map_err(|e| format!("cannot access {}: {e}", image_path.display()))?;
    if meta.len() > MAX_ART_BYTES as u64 {
        return Err("selected image exceeds 8 MiB limit".to_string());
    }
    let bytes =
        fs::read(image_path).map_err(|e| format!("cannot read {}: {e}", image_path.display()))?;
    let art = decode_and_resize_cover(&bytes)?;
    save_cached_art(cache_dir, &art_cache_key(entry), &art)?;
    Ok(art)
}

/// Resolve cover art from local cache or embedded `.szvd` / loose package assets.
#[must_use]
pub fn resolve_local_or_embedded_art(cache_dir: &Path, entry: &LibraryEntry) -> Option<DecodedArt> {
    let key = art_cache_key(entry);
    if let Some(cached) = load_cached_art_with_suffix(cache_dir, &key, ART_CACHE_VERSION_SUFFIX) {
        return Some(cached);
    }
    if let Some(art) = extract_embedded_art(entry) {
        let _ = save_cached_art(cache_dir, &key, &art);
        return Some(art);
    }
    load_cached_art_with_suffix(cache_dir, &key, "")
}

/// Inspect a `.szvd` archive or loose directory for embedded package cover art.
///
/// Checks `MicrosoftGame.config` (`ShellVisuals` logo attributes) first, then
/// falls back to a bounded breadth-first scan of `.png`/`.jpg`/`.webp` assets.
#[must_use]
pub fn extract_embedded_art(entry: &LibraryEntry) -> Option<DecodedArt> {
    let vfs_box: Box<dyn TitleVfs> = match entry.kind {
        EntryKind::LooseDir => Box::new(LooseDirVfs::open(&entry.path).ok()?),
        EntryKind::SzvdBase | EntryKind::SzvdDelta => Box::new(SzvdReader::open(&entry.path).ok()?),
    };
    extract_embedded_art_from_vfs(vfs_box.as_ref())
}

fn extract_embedded_art_from_vfs(vfs: &dyn TitleVfs) -> Option<DecodedArt> {
    // 1. Check MicrosoftGame.config (root or 1 level deep) for ShellVisuals assets.
    let mut config_candidates = vec!["MicrosoftGame.config".to_string()];
    if let Ok(root_entries) = vfs.read_dir("") {
        for child in root_entries {
            if child.kind == VfsNodeKind::Directory
                && let Ok(sub_entries) = vfs.read_dir(&child.path)
            {
                for sub in sub_entries {
                    if sub.name.eq_ignore_ascii_case("MicrosoftGame.config") {
                        config_candidates.push(sub.path);
                    }
                }
            }
        }
    }

    for cfg_path in config_candidates {
        if let Some(bytes) = read_vfs_bounded(vfs, &cfg_path, 512 * 1024)
            && let Ok(xml) = std::str::from_utf8(&bytes)
        {
            let parent_dir = cfg_path.rsplit_once('/').map_or("", |(parent, _)| parent);
            for rel in parse_shell_visuals_art_paths(xml) {
                let norm_rel = rel.replace('\\', "/");
                let trimmed = norm_rel.trim_start_matches('/');
                let candidate = if parent_dir.is_empty() {
                    trimmed.to_string()
                } else {
                    format!("{parent_dir}/{trimmed}")
                };
                if let Some(img_bytes) = read_vfs_bounded(vfs, &candidate, MAX_ART_BYTES)
                    && let Ok(art) = decode_and_resize_cover(&img_bytes)
                {
                    return Some(art);
                }
                if !parent_dir.is_empty()
                    && let Some(img_bytes) = read_vfs_bounded(vfs, trimmed, MAX_ART_BYTES)
                    && let Ok(art) = decode_and_resize_cover(&img_bytes)
                {
                    return Some(art);
                }
            }
        }
    }

    // 2. Bounded BFS fallback for embedded PNG/JPG/WebP assets.
    let mut queue = VecDeque::new();
    queue.push_back((String::new(), 0usize));
    let mut visited_entries = 0usize;
    let mut candidates: Vec<(i32, String)> = Vec::new();

    while let Some((dir, depth)) = queue.pop_front() {
        if depth > 3 || visited_entries >= 500 {
            break;
        }
        let Ok(children) = vfs.read_dir(&dir) else {
            continue;
        };
        for child in children {
            visited_entries += 1;
            if visited_entries > 500 {
                break;
            }
            match child.kind {
                VfsNodeKind::Directory => {
                    if depth < 3 {
                        queue.push_back((child.path, depth + 1));
                    }
                }
                VfsNodeKind::File => {
                    if child.size > 0
                        && child.size <= MAX_ART_BYTES as u64
                        && is_supported_image_name(&child.name)
                    {
                        candidates.push((score_art_candidate(&child.path, child.size), child.path));
                    }
                }
            }
        }
    }

    candidates.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    for (_, path) in candidates.into_iter().take(6) {
        if let Some(bytes) = read_vfs_bounded(vfs, &path, MAX_ART_BYTES)
            && let Ok(art) = decode_and_resize_cover(&bytes)
        {
            return Some(art);
        }
    }
    None
}

fn read_vfs_bounded(vfs: &dyn TitleVfs, path: &str, max_bytes: usize) -> Option<Vec<u8>> {
    let handle = vfs.open(path).ok()?;
    let size = handle.size();
    if size == 0 || size > max_bytes as u64 {
        return None;
    }
    let mut buf = vec![0u8; size as usize];
    let mut offset = 0usize;
    while offset < buf.len() {
        let n = vfs
            .read_at(&handle, offset as u64, &mut buf[offset..])
            .ok()?;
        if n == 0 {
            break;
        }
        offset += n;
    }
    buf.truncate(offset);
    (!buf.is_empty()).then_some(buf)
}

/// Extract image asset paths from `<ShellVisuals ...>` in `MicrosoftGame.config`.
#[must_use]
pub fn parse_shell_visuals_art_paths(xml: &str) -> Vec<String> {
    let lower = xml.to_ascii_lowercase();
    let Some(start) = lower.find("<shellvisuals") else {
        return Vec::new();
    };
    let rest = &xml[start..];
    let end = rest.find('>').unwrap_or(rest.len());
    let tag = &rest[..end];

    let preferred_attrs = [
        "Square480x480Logo",
        "Square150x150Logo",
        "StoreLogo",
        "Wide310x150Logo",
        "SplashScreenImage",
        "Square44x44Logo",
    ];
    let mut out = Vec::new();
    for attr in preferred_attrs {
        if let Some(val) = extract_xml_attr_ci(tag, attr)
            && !val.trim().is_empty()
        {
            out.push(val.trim().to_string());
        }
    }
    out
}

fn extract_xml_attr_ci(tag: &str, attr_name: &str) -> Option<String> {
    let lower_tag = tag.to_ascii_lowercase();
    let needle = format!("{}=", attr_name.to_ascii_lowercase());
    let mut search_from = 0usize;
    while let Some(pos) = lower_tag[search_from..].find(&needle) {
        let abs = search_from + pos;
        let prev_ok = abs == 0 || tag.as_bytes()[abs - 1].is_ascii_whitespace();
        if prev_ok {
            let after_eq = tag[abs + needle.len()..].trim_start();
            let quote = after_eq.chars().next()?;
            if quote == '"' || quote == '\'' {
                let inner = &after_eq[1..];
                if let Some(close) = inner.find(quote) {
                    return Some(inner[..close].to_string());
                }
            }
        }
        search_from = abs + needle.len();
    }
    None
}

fn is_supported_image_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.ends_with(".png")
        || lower.ends_with(".jpg")
        || lower.ends_with(".jpeg")
        || lower.ends_with(".webp")
}

fn score_art_candidate(path: &str, size: u64) -> i32 {
    let lower = path.to_ascii_lowercase();
    let mut score = 0i32;
    if lower.contains("cover") || lower.contains("boxart") || lower.contains("grid") {
        score += 100;
    }
    if lower.contains("square150") || lower.contains("square480") || lower.contains("storelogo") {
        score += 90;
    }
    if lower.contains("logo") || lower.contains("icon") {
        score += 60;
    }
    if lower.contains("splash") || lower.contains("banner") || lower.contains("wide") {
        score += 40;
    }
    if size >= 2048 {
        score += 15;
    }
    if lower.ends_with(".png") {
        score += 5;
    }
    score
}

/// Clean a title string for online cover art search queries.
#[must_use]
pub fn clean_search_title(display_name: &str) -> String {
    let mut s = display_name.replace(['_', '.'], " ");
    for suffix in [" delta", " patch", " update", " dlc"] {
        let lower = s.to_ascii_lowercase();
        if let Some(idx) = lower.rfind(suffix)
            && idx > 3
        {
            s.truncate(idx);
        }
    }
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[derive(Debug, Deserialize)]
struct SgdbSearchResp {
    success: bool,
    #[serde(default)]
    data: Vec<SgdbGame>,
}

#[derive(Debug, Deserialize)]
struct SgdbGame {
    id: u64,
    #[serde(default)]
    name: String,
}

#[derive(Debug, Deserialize)]
struct SgdbGridsResp {
    success: bool,
    #[serde(default)]
    data: Vec<SgdbGrid>,
}

#[derive(Debug, Deserialize)]
struct SgdbGrid {
    url: String,
}

#[derive(Debug, Deserialize)]
struct SteamSearchResp {
    #[serde(default)]
    items: Vec<SteamSearchItem>,
}

#[derive(Debug, Deserialize)]
struct SteamSearchItem {
    id: u64,
    #[serde(default)]
    name: String,
    #[serde(default)]
    tiny_image: String,
}

fn normalize_title_words(s: &str) -> Vec<String> {
    s.split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(str::to_ascii_lowercase)
        .collect()
}

/// Return a confidence score (`Some(score)`) when `candidate` is a genuine
/// match for `query`, or `None` when it is unrelated.
#[must_use]
pub fn match_title_confidence(candidate: &str, query: &str) -> Option<u32> {
    let q_words = normalize_title_words(query);
    let c_words = normalize_title_words(candidate);
    if q_words.is_empty() || c_words.is_empty() {
        return None;
    }
    if c_words == q_words {
        return Some(100);
    }
    // Candidate starts with the exact query word sequence and adds at most 2 edition/subtitle words.
    if c_words.len() >= q_words.len()
        && c_words[..q_words.len()] == q_words[..]
        && c_words.len() <= q_words.len() + 2
    {
        return Some(85);
    }
    // All query words appear in order inside candidate with at most 2 extra words total.
    let mut qi = 0usize;
    for cw in &c_words {
        if qi < q_words.len() && cw == &q_words[qi] {
            qi += 1;
        }
    }
    if qi == q_words.len() && c_words.len() <= q_words.len() + 2 {
        return Some(70);
    }
    None
}

fn select_best_match<'a, T>(
    items: &'a [T],
    query: &str,
    get_name: impl Fn(&T) -> &str,
) -> Option<&'a T> {
    items
        .iter()
        .filter_map(|item| match_title_confidence(get_name(item), query).map(|score| (score, item)))
        .max_by_key(|(score, _)| *score)
        .map(|(_, item)| item)
}

/// Fetch cover art online using SteamGridDB (when `steamgriddb_api_key` is
/// supplied) or the zero-key public Steam Store search fallback.
pub fn fetch_online_art(
    cache_dir: &Path,
    entry: &LibraryEntry,
    steamgriddb_api_key: &str,
) -> Result<DecodedArt, String> {
    let query = clean_search_title(&entry.display_name);
    if query.is_empty() {
        return Err("empty title name".to_string());
    }

    let config = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(10)))
        .user_agent("Nyxia/0.1 (+https://github.com/jdominick05/nyxia)")
        .build();
    let agent: ureq::Agent = config.into();

    let key = steamgriddb_api_key.trim();
    if !key.is_empty()
        && let Ok(art) = fetch_steamgriddb(&agent, &query, key)
    {
        save_cached_art(cache_dir, &art_cache_key(entry), &art)?;
        return Ok(art);
    }

    let art = fetch_steam_store(&agent, &query)?;
    save_cached_art(cache_dir, &art_cache_key(entry), &art)?;
    Ok(art)
}

fn fetch_steamgriddb(
    agent: &ureq::Agent,
    query: &str,
    api_key: &str,
) -> Result<DecodedArt, String> {
    let encoded = percent_encode_query(query);
    let search_url = format!("https://www.steamgriddb.com/api/v2/search/autocomplete/{encoded}");
    let auth = format!("Bearer {api_key}");
    let search: SgdbSearchResp = agent
        .get(&search_url)
        .header("Authorization", &auth)
        .call()
        .map_err(|e| format!("SteamGridDB search failed: {e}"))?
        .body_mut()
        .read_json()
        .map_err(|e| format!("SteamGridDB JSON error: {e}"))?;

    if !search.success || search.data.is_empty() {
        return Err("no SteamGridDB match found".to_string());
    }

    let game = select_best_match(&search.data, query, |g| &g.name)
        .ok_or_else(|| format!("no confident SteamGridDB match found for \"{query}\""))?;
    let game_id = game.id;
    let grids_url = format!(
        "https://www.steamgriddb.com/api/v2/grids/game/{game_id}?dimensions=600x900,342x482"
    );
    let mut grids: SgdbGridsResp = agent
        .get(&grids_url)
        .header("Authorization", &auth)
        .call()
        .map_err(|e| format!("SteamGridDB grids failed: {e}"))?
        .body_mut()
        .read_json()
        .map_err(|e| format!("SteamGridDB grids JSON error: {e}"))?;

    if !grids.success || grids.data.is_empty() {
        let fallback_url = format!("https://www.steamgriddb.com/api/v2/grids/game/{game_id}");
        grids = agent
            .get(&fallback_url)
            .header("Authorization", &auth)
            .call()
            .map_err(|e| format!("SteamGridDB fallback failed: {e}"))?
            .body_mut()
            .read_json()
            .map_err(|e| format!("SteamGridDB fallback JSON error: {e}"))?;
    }

    let img_url = grids
        .data
        .first()
        .map(|g| g.url.as_str())
        .ok_or_else(|| "SteamGridDB returned no grid images".to_string())?;
    download_and_decode_image(agent, img_url)
}

fn fetch_steam_store(agent: &ureq::Agent, query: &str) -> Result<DecodedArt, String> {
    let encoded = percent_encode_query(query);
    let url =
        format!("https://store.steampowered.com/api/storesearch/?term={encoded}&l=english&cc=US");
    let resp: SteamSearchResp = agent
        .get(&url)
        .call()
        .map_err(|e| format!("online art search failed: {e}"))?
        .body_mut()
        .read_json()
        .map_err(|e| format!("online art response invalid: {e}"))?;

    let item = select_best_match(&resp.items, query, |i| &i.name)
        .ok_or_else(|| format!("no confident cover art match found for \"{query}\""))?;

    let candidates = [
        format!(
            "https://shared.fastly.steamstatic.com/store_item_assets/steam/apps/{}/library_600x900.jpg",
            item.id
        ),
        format!(
            "https://shared.fastly.steamstatic.com/store_item_assets/steam/apps/{}/header.jpg",
            item.id
        ),
        item.tiny_image.clone(),
    ];

    let mut last_err = String::from("no downloadable cover image");
    for candidate in candidates {
        if candidate.is_empty() {
            continue;
        }
        match download_and_decode_image(agent, &candidate) {
            Ok(art) => return Ok(art),
            Err(err) => last_err = err,
        }
    }
    Err(last_err)
}

fn download_and_decode_image(agent: &ureq::Agent, url: &str) -> Result<DecodedArt, String> {
    let bytes = agent
        .get(url)
        .call()
        .map_err(|e| format!("image download failed: {e}"))?
        .body_mut()
        .with_config()
        .limit(MAX_ART_BYTES as u64)
        .read_to_vec()
        .map_err(|e| format!("image read failed: {e}"))?;
    decode_and_resize_cover(&bytes)
}

fn percent_encode_query(input: &str) -> String {
    let mut out = String::with_capacity(input.len() * 2);
    for b in input.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else if b == b' ' {
            out.push_str("%20");
        } else {
            use std::fmt::Write;
            let _ = write!(&mut out, "%{b:02X}");
        }
    }
    out
}

/// Paint a crisp procedural cover tile when no cached or embedded image exists.
pub fn paint_procedural_cover(
    ui: &mut egui::Ui,
    rect: Rect,
    entry: &LibraryEntry,
    palette: &ThemePalette,
) {
    let painter = ui.painter_at(rect);
    let bg = if palette.is_dark {
        palette.bg_card_elevated
    } else {
        palette.accent_soft_bg
    };
    let border = match entry.kind {
        EntryKind::SzvdBase => palette.border,
        EntryKind::SzvdDelta => palette.badge_info_border,
        EntryKind::LooseDir => palette.border_subtle,
    };
    painter.rect(
        rect,
        CornerRadius::same(7),
        bg,
        Stroke::new(1.2, border),
        egui::StrokeKind::Inside,
    );

    // Subtle geometric accent strip along the top edge.
    let top_bar = Rect::from_min_max(rect.min, Pos2::new(rect.max.x, rect.min.y + 4.0));
    let bar_color = match entry.kind {
        EntryKind::SzvdBase => palette.accent,
        EntryKind::SzvdDelta => palette.badge_info_fg,
        EntryKind::LooseDir => palette.text_muted,
    };
    painter.rect_filled(top_bar, CornerRadius::same(2), bar_color);

    // Monogram initials centered in the cover tile.
    let initials = title_initials(&entry.display_name);
    let center = Pos2::new(rect.center().x, rect.center().y - 6.0);
    let initials_size = (rect.width() * 0.24).clamp(18.0, 34.0);
    painter.text(
        center,
        egui::Align2::CENTER_CENTER,
        initials,
        FontId::proportional(initials_size),
        if palette.is_dark {
            palette.accent_soft
        } else {
            palette.accent_bright
        },
    );

    // Bottom format pill strip inside cover tile.
    painter.text(
        Pos2::new(rect.center().x, rect.max.y - 12.0),
        egui::Align2::CENTER_CENTER,
        entry.kind.badge_label(),
        FontId::proportional(9.5),
        palette.text_muted,
    );
}

fn title_initials(name: &str) -> String {
    let mut chars = Vec::new();
    for word in name
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|w| !w.is_empty())
    {
        if let Some(ch) = word.chars().next() {
            chars.push(ch.to_ascii_uppercase());
            if chars.len() == 2 {
                break;
            }
        }
    }
    if chars.is_empty() {
        "NX".to_string()
    } else {
        chars.into_iter().collect()
    }
}

/// Rasterize the theme-aware hexagonal `NX` window/taskbar icon (`64x64` RGBA).
#[must_use]
pub fn build_nx_window_icon(palette: &ThemePalette) -> IconData {
    const SIZE: usize = 64;
    let mut rgba = vec![0u8; SIZE * SIZE * 4];
    let c = (SIZE as f32) * 0.5;
    let r = 28.0f32;

    let fill_color = palette.bg_card.to_array();
    let border_color = palette.accent.to_array();
    let n_color = palette.text_primary.to_array();
    let x_color = palette.accent_bright.to_array();

    for y in 0..SIZE {
        for x in 0..SIZE {
            let px = x as f32 + 0.5;
            let py = y as f32 + 0.5;
            let dx = (px - c).abs();
            let dy = (py - c).abs();
            // Pointy-top regular hexagon SDF: max(dx * cos(30) + dy * sin(30), dx) - inradius
            let hex_dist = (dx * 0.866_025_4 + dy * 0.5).max(dx) - (r * 0.866_025_4);
            let off = (y * SIZE + x) * 4;
            if hex_dist <= 0.0 {
                let px_color = if hex_dist >= -2.4 {
                    border_color
                } else {
                    fill_color
                };
                rgba[off..off + 4].copy_from_slice(&px_color);
            }
        }
    }

    // Draw "N" (left half) and "X" (right half) strokes over the hexagon.
    let s = r * 0.46;
    let n_left = c - s * 0.92;
    let n_right = c - s * 0.18;
    let top = c - s * 0.58;
    let bot = c + s * 0.58;
    draw_thick_segment(&mut rgba, SIZE, (n_left, bot), (n_left, top), 2.1, n_color);
    draw_thick_segment(&mut rgba, SIZE, (n_left, top), (n_right, bot), 2.1, n_color);
    draw_thick_segment(
        &mut rgba,
        SIZE,
        (n_right, bot),
        (n_right, top),
        2.1,
        n_color,
    );

    let x_left = c + s * 0.14;
    let x_right = c + s * 0.92;
    draw_thick_segment(&mut rgba, SIZE, (x_left, top), (x_right, bot), 2.2, x_color);
    draw_thick_segment(&mut rgba, SIZE, (x_right, top), (x_left, bot), 2.2, x_color);

    IconData {
        rgba,
        width: SIZE as u32,
        height: SIZE as u32,
    }
}

fn draw_thick_segment(
    rgba: &mut [u8],
    size: usize,
    a: (f32, f32),
    b: (f32, f32),
    radius: f32,
    color: [u8; 4],
) {
    let abx = b.0 - a.0;
    let aby = b.1 - a.1;
    let ab_len2 = abx * abx + aby * aby;
    let r2 = radius * radius;
    for y in 0..size {
        for x in 0..size {
            let px = x as f32 + 0.5;
            let py = y as f32 + 0.5;
            let t = if ab_len2 > 0.0 {
                (((px - a.0) * abx + (py - a.1) * aby) / ab_len2).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let cx = a.0 + abx * t;
            let cy = a.1 + aby * t;
            let dist2 = (px - cx) * (px - cx) + (py - cy) * (py - cy);
            if dist2 <= r2 {
                let off = (y * size + x) * 4;
                rgba[off..off + 4].copy_from_slice(&color);
            }
        }
    }
}

/// Paint a rounded aspect-fill cover texture into `rect` with no letterbox bars.
pub fn paint_cover_texture(
    ui: &mut egui::Ui,
    rect: Rect,
    texture: &egui::TextureHandle,
    palette: &ThemePalette,
) {
    let inner = rect.shrink(1.0);
    let tex_size = texture.resolution_vec2();
    let rect_aspect = (inner.width() / inner.height().max(1.0)).max(0.01);
    let tex_aspect = (tex_size.x / tex_size.y.max(1.0)).max(0.01);
    let uv = if tex_aspect > rect_aspect {
        let half_u = 0.5 * (rect_aspect / tex_aspect);
        Rect::from_min_max(Pos2::new(0.5 - half_u, 0.0), Pos2::new(0.5 + half_u, 1.0))
    } else {
        let half_v = 0.5 * (tex_aspect / rect_aspect);
        Rect::from_min_max(Pos2::new(0.0, 0.5 - half_v), Pos2::new(1.0, 0.5 + half_v))
    };

    egui::Image::new((texture.id(), inner.size()))
        .uv(uv)
        .corner_radius(CornerRadius::same(6))
        .paint_at(ui, inner);

    ui.painter().rect_stroke(
        rect,
        CornerRadius::same(7),
        Stroke::new(1.0, palette.border_subtle),
        egui::StrokeKind::Inside,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::theme::ThemeId;
    use nyxia_vfs::{SzvdOptions, SzvdWriter};

    fn make_test_png_bytes(w: u32, h: u32, rgba: [u8; 4]) -> Vec<u8> {
        let mut img = image::RgbaImage::new(w, h);
        for px in img.pixels_mut() {
            *px = image::Rgba(rgba);
        }
        let mut out = Vec::new();
        img.write_to(&mut std::io::Cursor::new(&mut out), ImageFormat::Png)
            .expect("encode test png");
        out
    }

    #[test]
    fn window_icon_has_expected_dimensions_and_alpha() {
        let icon = build_nx_window_icon(&ThemeId::EmeraldDark.palette());
        assert_eq!(icon.width, 64);
        assert_eq!(icon.height, 64);
        assert_eq!(icon.rgba.len(), 64 * 64 * 4);
        // Corner pixel (0,0) is outside hexagon -> transparent.
        assert_eq!(icon.rgba[3], 0);
        // Center region has opaque pixels.
        let center_alpha = icon.rgba[(32 * 64 + 32) * 4 + 3];
        assert_eq!(center_alpha, 255);
    }

    #[test]
    fn window_icon_recolors_per_theme() {
        let emerald = build_nx_window_icon(&ThemeId::EmeraldDark.palette());
        for theme in [ThemeId::AmberDark, ThemeId::BlueDark, ThemeId::MonoDark] {
            let themed = build_nx_window_icon(&theme.palette());
            assert_ne!(themed.rgba, emerald.rgba, "{theme:?} icon matched emerald");
            let accent = theme.palette().accent.to_array();
            let has_accent_pixel = themed.rgba.chunks_exact(4).any(|px| px == accent);
            assert!(
                has_accent_pixel,
                "{theme:?} icon missing active accent border"
            );
            let emerald_accent = [16u8, 185, 129, 255];
            let has_emerald = themed.rgba.chunks_exact(4).any(|px| px == emerald_accent);
            assert!(!has_emerald, "{theme:?} icon leaked emerald accent");
        }
    }

    #[test]
    fn parses_microsoft_game_config_shell_visuals() {
        let xml = r#"<?xml version="1.0" encoding="utf-8"?>
<Game configVersion="1">
  <ShellVisuals DefaultDisplayName="Sample Title"
                Square150x150Logo="Assets\Square150.png"
                StoreLogo="Assets\Store.png"
                SplashScreenImage="Assets\Splash.png" />
</Game>"#;
        let paths = parse_shell_visuals_art_paths(xml);
        assert_eq!(
            paths,
            vec![
                r"Assets\Square150.png",
                r"Assets\Store.png",
                r"Assets\Splash.png"
            ]
        );
    }

    #[test]
    fn extracts_embedded_art_from_szvd_manifest_and_fallback() {
        let root = std::env::temp_dir().join(format!("nyxia-art-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let pkg_a = root.join("pkg_manifest");
        let pkg_b = root.join("pkg_fallback");
        fs::create_dir_all(pkg_a.join("Assets")).unwrap();
        fs::create_dir_all(pkg_b.join("media")).unwrap();

        let png_bytes = make_test_png_bytes(64, 64, [16, 185, 129, 255]);
        fs::write(pkg_a.join("Assets/Square150.png"), &png_bytes).unwrap();
        fs::write(
            pkg_a.join("MicrosoftGame.config"),
            br#"<Game><ShellVisuals Square150x150Logo="Assets\Square150.png" /></Game>"#,
        )
        .unwrap();
        fs::write(pkg_b.join("media/cover_art.png"), &png_bytes).unwrap();

        let szvd_a = root.join("a.szvd");
        let szvd_b = root.join("b.szvd");
        SzvdWriter::pack_dir(&pkg_a, &szvd_a, SzvdOptions::default()).unwrap();
        SzvdWriter::pack_dir(&pkg_b, &szvd_b, SzvdOptions::default()).unwrap();

        let reader_a = SzvdReader::open(&szvd_a).unwrap();
        let art_a = extract_embedded_art_from_vfs(&reader_a).expect("manifest art");
        assert_eq!((art_a.width, art_a.height), (64, 64));

        let reader_b = SzvdReader::open(&szvd_b).unwrap();
        let art_b = extract_embedded_art_from_vfs(&reader_b).expect("fallback art");
        assert_eq!((art_b.width, art_b.height), (64, 64));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn title_matcher_accepts_exact_and_rejects_unrelated_hits() {
        assert!(match_title_confidence("Sample Title", "Sample Title").is_some());
        assert!(
            match_title_confidence("Sample Title: Definitive Edition", "Sample Title").is_some()
        );
        assert!(
            match_title_confidence(
                "Visual Novel Maker - Dark Horror ME Sample Collection",
                "Sample Dark"
            )
            .is_none()
        );
        assert!(match_title_confidence("Unrelated Other App", "Sample Title").is_none());
    }

    #[test]
    fn upgrades_legacy_cache_for_embedded_art_while_preserving_custom_legacy_art() {
        let root = std::env::temp_dir().join(format!(
            "nyxia-art-cache-upgrade-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        let cache_dir = root.join("art-cache");
        let pkg_dir = root.join("pkg");
        let loose_no_art = root.join("loose_custom");
        fs::create_dir_all(&cache_dir).unwrap();
        fs::create_dir_all(pkg_dir.join("Assets")).unwrap();
        fs::create_dir_all(&loose_no_art).unwrap();

        let hi_res_png = make_test_png_bytes(400, 400, [245, 158, 11, 255]);
        fs::write(pkg_dir.join("Assets/Square150.png"), &hi_res_png).unwrap();
        fs::write(
            pkg_dir.join("MicrosoftGame.config"),
            br#"<Game><ShellVisuals Square150x150Logo="Assets\Square150.png" /></Game>"#,
        )
        .unwrap();
        let szvd_path = root.join("sample.szvd");
        SzvdWriter::pack_dir(&pkg_dir, &szvd_path, SzvdOptions::default()).unwrap();

        let szvd_entry = LibraryEntry {
            display_name: "Sample".to_string(),
            path: szvd_path,
            kind: EntryKind::SzvdBase,
            logical_bytes: 0,
            container_bytes: 0,
            file_count: 2,
            dir_count: 1,
            whiteout_count: 0,
            chunk_size: 128 * 1024,
            chunk_count: 1,
            zero_chunks: 0,
            raw_chunks: 0,
            zstd_chunks: 1,
            parent_ref_chunks: 0,
            root_hash_hex: "0123456789abcdef0123456789abcdef".to_string(),
            parent_root_hash_hex: String::new(),
            verify_status: crate::library::VerifyStatus::Unverified,
            delta_overlays: Vec::new(),
        };
        let szvd_key = art_cache_key(&szvd_entry);
        let legacy_png = make_test_png_bytes(160, 160, [16, 185, 129, 255]);
        fs::write(cache_dir.join(format!("{szvd_key}.png")), &legacy_png).unwrap();

        // Embedded art should bypass stale legacy cache and re-extract at 360x360 into _v2.
        let upgraded =
            resolve_local_or_embedded_art(&cache_dir, &szvd_entry).expect("upgraded art");
        assert_eq!((upgraded.width, upgraded.height), (360, 360));
        assert!(
            cache_dir
                .join(format!("{szvd_key}{ART_CACHE_VERSION_SUFFIX}.png"))
                .is_file()
        );

        // User-chosen custom art without embedded fallback must still be preserved via legacy cache.
        let custom_entry = LibraryEntry {
            display_name: "Custom".to_string(),
            path: loose_no_art,
            kind: EntryKind::LooseDir,
            logical_bytes: 0,
            container_bytes: 0,
            file_count: 0,
            dir_count: 0,
            whiteout_count: 0,
            chunk_size: 0,
            chunk_count: 0,
            zero_chunks: 0,
            raw_chunks: 0,
            zstd_chunks: 0,
            parent_ref_chunks: 0,
            root_hash_hex: "loose-dir".to_string(),
            parent_root_hash_hex: String::new(),
            verify_status: crate::library::VerifyStatus::Unverified,
            delta_overlays: Vec::new(),
        };
        let custom_key = art_cache_key(&custom_entry);
        fs::write(cache_dir.join(format!("{custom_key}.png")), &legacy_png).unwrap();
        let preserved =
            resolve_local_or_embedded_art(&cache_dir, &custom_entry).expect("preserved custom art");
        assert_eq!((preserved.width, preserved.height), (160, 160));

        let _ = fs::remove_dir_all(&root);
    }
}
