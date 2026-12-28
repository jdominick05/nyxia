//! Cover artwork resolution, caching, online fetching, procedural fallback,
//! and native `NX` window/taskbar icon rasterization.

use std::collections::VecDeque;
use std::f32::consts::TAU;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use egui::{Color32, ColorImage, CornerRadius, FontId, IconData, Pos2, Rect, Stroke, Vec2};
use image::imageops::FilterType;
use image::{ImageFormat, ImageReader, Limits};
use nyxia_vfs::{LooseDirVfs, SzvdReader, TitleVfs, VfsNodeKind};
use serde::Deserialize;

use crate::library::{EntryKind, LibraryEntry, encode_hex};
use crate::theme::{self, ThemePalette};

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

fn find_microsoft_game_config_paths(vfs: &dyn TitleVfs) -> Vec<String> {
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
    config_candidates
}

/// Extract the publisher-supplied `<ShellVisuals DefaultDisplayName="...">` from
/// `MicrosoftGame.config` inside `vfs`, checking the root and one directory level deep.
///
/// Returns `None` when the file is absent, the attribute is missing or blank, or the value is an
/// unresolved `ms-resource:` reference. Never falls back to folder or file names.
#[must_use]
pub fn extract_default_display_name_from_vfs(vfs: &dyn TitleVfs) -> Option<String> {
    for cfg_path in find_microsoft_game_config_paths(vfs) {
        if let Some(bytes) = read_vfs_bounded(vfs, &cfg_path, 512 * 1024)
            && let Ok(xml) = std::str::from_utf8(&bytes)
            && let Some(name) = parse_shell_visuals_default_display_name(xml)
        {
            return Some(name);
        }
    }
    None
}

fn extract_embedded_art_from_vfs(vfs: &dyn TitleVfs) -> Option<DecodedArt> {
    // 1. Check MicrosoftGame.config (root or 1 level deep) for ShellVisuals assets.
    let config_candidates = find_microsoft_game_config_paths(vfs);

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

/// Extract `DefaultDisplayName` from `<ShellVisuals ...>` in `MicrosoftGame.config`.
///
/// Unescapes standard XML attribute entities and rejects empty values or unresolved
/// `ms-resource:` references so callers never publish raw resource keys.
#[must_use]
pub fn parse_shell_visuals_default_display_name(xml: &str) -> Option<String> {
    let lower = xml.to_ascii_lowercase();
    let start = lower.find("<shellvisuals")?;
    let rest = &xml[start..];
    let end = rest.find('>').unwrap_or(rest.len());
    let tag = &rest[..end];
    let raw = extract_xml_attr_ci(tag, "DefaultDisplayName")?;
    let unescaped = unescape_basic_xml_entities(&raw);
    let trimmed = unescaped.trim();
    if trimmed.is_empty() || trimmed.to_ascii_lowercase().starts_with("ms-resource:") {
        return None;
    }
    Some(trimmed.to_string())
}

fn unescape_basic_xml_entities(input: &str) -> String {
    if !input.contains('&') {
        return input.to_string();
    }
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(amp) = rest.find('&') {
        out.push_str(&rest[..amp]);
        let after = &rest[amp..];
        if let Some(tail) = after.strip_prefix("&amp;") {
            out.push('&');
            rest = tail;
        } else if let Some(tail) = after.strip_prefix("&quot;") {
            out.push('"');
            rest = tail;
        } else if let Some(tail) = after.strip_prefix("&apos;") {
            out.push('\'');
            rest = tail;
        } else if let Some(tail) = after.strip_prefix("&lt;") {
            out.push('<');
            rest = tail;
        } else if let Some(tail) = after.strip_prefix("&gt;") {
            out.push('>');
            rest = tail;
        } else {
            out.push('&');
            rest = &after[1..];
        }
    }
    out.push_str(rest);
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

/// Paint a crisp deterministic 2:3 procedural geometric poster cover when no
/// cached or embedded image exists.
///
/// Every painted color is derived strictly from `palette` (never hardcoded RGB)
/// so non-emerald themes stay 100% free of accent color leakage.
pub fn paint_procedural_cover(
    ui: &mut egui::Ui,
    rect: Rect,
    entry: &LibraryEntry,
    palette: &ThemePalette,
) {
    let cp = palette.for_dark_overlay();
    let motif = procedural_motif_index(entry);

    let (well_tint, primary, bright, soft) = match motif {
        0 => (
            cp.accent_soft_bg,
            cp.accent,
            cp.accent_bright,
            cp.accent_soft,
        ),
        1 => (
            cp.badge_info_bg,
            cp.badge_info_border.lerp_to_gamma(cp.badge_info_fg, 0.38),
            cp.badge_info_fg,
            cp.badge_info_fg.lerp_to_gamma(cp.text_primary, 0.45),
        ),
        2 => (
            cp.badge_warn_bg,
            cp.badge_warn_border.lerp_to_gamma(cp.badge_warn_fg, 0.48),
            cp.badge_warn_fg,
            cp.badge_warn_fg.lerp_to_gamma(cp.text_primary, 0.45),
        ),
        _ => (
            cp.bg_canvas.lerp_to_gamma(cp.accent_soft_bg, 0.72),
            cp.accent,
            cp.accent_bright,
            cp.accent_soft,
        ),
    };

    let outer_radius = CornerRadius::same(8);
    let well_base = cp.bg_canvas.lerp_to_gamma(well_tint, 0.46);
    let well_deep = cp.bg_canvas.lerp_to_gamma(well_tint, 0.18);
    let painter = ui.painter_at(rect);

    // 1. Base rounded dark poster card.
    painter.rect_filled(rect, outer_radius, well_base);

    // 2. Subtle layered depth bands clipped strictly inside `rect.shrink(3.0)`.
    let inner = rect.shrink(3.0);
    let is_large = rect.width() >= 130.0;
    let crest_h = if is_large {
        (rect.height() * 0.30).clamp(62.0, 82.0)
    } else {
        (rect.height() * 0.28).clamp(20.0, 28.0)
    };
    let art_bottom = (rect.bottom() - crest_h).max(inner.top() + 18.0);
    let art_bounds = Rect::from_min_max(inner.min, Pos2::new(inner.max.x, art_bottom));
    let art_painter = ui.painter_at(art_bounds);

    let band_count = 6usize;
    let band_h = art_bounds.height() / band_count as f32;
    for i in 0..band_count {
        let t = i as f32 / (band_count - 1) as f32;
        // Peak gentle glow near the vertical middle of the art well.
        let glow = (1.0 - (t - 0.42).abs() * 1.9).clamp(0.0, 1.0);
        let col = well_deep.lerp_to_gamma(well_tint, 0.35 + glow * 0.65);
        let y0 = art_bounds.top() + i as f32 * band_h;
        let y1 = (y0 + band_h + 0.5).min(art_bounds.bottom());
        let band_rect = Rect::from_min_max(
            Pos2::new(art_bounds.left(), y0),
            Pos2::new(art_bounds.right(), y1),
        );
        let band_radius = if i == 0 {
            CornerRadius {
                nw: 6,
                ne: 6,
                sw: 0,
                se: 0,
            }
        } else {
            CornerRadius::ZERO
        };
        art_painter.rect_filled(band_rect, band_radius, col);
    }

    // Subtle precision micro-grid on large grid posters.
    if is_large {
        let grid_col = primary.gamma_multiply(0.08);
        let grid_stroke = Stroke::new(1.0, grid_col);
        let step = (art_bounds.width() / 6.0).max(24.0);
        let mut gx = art_bounds.left() + step;
        while gx < art_bounds.right() - 4.0 {
            art_painter.line_segment(
                [
                    Pos2::new(gx, art_bounds.top()),
                    Pos2::new(gx, art_bounds.bottom()),
                ],
                grid_stroke,
            );
            gx += step;
        }
        let mut gy = art_bounds.top() + step;
        while gy < art_bounds.bottom() - 4.0 {
            art_painter.line_segment(
                [
                    Pos2::new(art_bounds.left(), gy),
                    Pos2::new(art_bounds.right(), gy),
                ],
                grid_stroke,
            );
            gy += step;
        }
    }

    // 3. Deterministic geometric motif centered cleanly in the art well.
    let art_center = Pos2::new(
        art_bounds.center().x,
        art_bounds.top() + art_bounds.height() * 0.48,
    );
    let r = (art_bounds.width().min(art_bounds.height()) * 0.39).max(12.0);
    match motif {
        0 => paint_motif_diamond_hex(
            &art_painter,
            art_bounds,
            art_center,
            r,
            well_deep,
            primary,
            bright,
            soft,
            is_large,
        ),
        1 => paint_motif_isometric_lattice(
            &art_painter,
            art_center,
            r,
            well_deep,
            primary,
            bright,
            soft,
            is_large,
        ),
        2 => paint_motif_faceted_prism(
            &art_painter,
            art_bounds,
            art_center,
            r,
            well_deep,
            primary,
            bright,
            soft,
            is_large,
        ),
        _ => paint_motif_concentric_target(
            &art_painter,
            art_center,
            r,
            well_deep,
            primary,
            bright,
            soft,
            is_large,
        ),
    }

    // 4. Bottom title crest strip (large grid poster) or compact monogram well.
    let crest_rect = Rect::from_min_max(
        Pos2::new(rect.left() + 1.0, art_bottom),
        Pos2::new(rect.right() - 1.0, rect.bottom() - 1.0),
    );
    painter.rect_filled(
        crest_rect,
        CornerRadius {
            nw: 0,
            ne: 0,
            sw: 7,
            se: 7,
        },
        cp.bg_canvas,
    );
    painter.line_segment(
        [
            Pos2::new(crest_rect.left() + 1.0, crest_rect.top()),
            Pos2::new(crest_rect.right() - 1.0, crest_rect.top()),
        ],
        Stroke::new(1.0, primary.gamma_multiply(0.24)),
    );

    if is_large {
        // Accent rule + two-line title crest + subtle metadata line.
        let pad_x = 12.0;
        let max_text_w = (crest_rect.width() - pad_x * 2.0).max(40.0);
        let accent_bar = Rect::from_min_size(
            Pos2::new(crest_rect.left() + pad_x, crest_rect.top() + 7.0),
            Vec2::new(22.0, 2.5),
        );
        painter.rect_filled(accent_bar, CornerRadius::same(1), bright);

        let (head, sub) = split_crest_title(&entry.display_name);
        let head_galley =
            egui::WidgetText::from(theme::text_section_title(head).color(cp.text_primary))
                .into_galley(
                    ui,
                    Some(egui::TextWrapMode::Truncate),
                    max_text_w,
                    egui::TextStyle::Body,
                );
        let head_y = crest_rect.top() + 13.0;
        painter.galley(
            Pos2::new(crest_rect.left() + pad_x, head_y),
            head_galley,
            cp.text_primary,
        );

        let sub_text = if sub.is_empty() {
            entry.kind.badge_label().to_string()
        } else {
            sub
        };
        let sub_galley =
            egui::WidgetText::from(theme::text_caption(sub_text).strong().color(bright))
                .into_galley(
                    ui,
                    Some(egui::TextWrapMode::Truncate),
                    max_text_w,
                    egui::TextStyle::Body,
                );
        let sub_y = head_y + 17.0;
        painter.galley(
            Pos2::new(crest_rect.left() + pad_x, sub_y),
            sub_galley,
            bright,
        );

        let files_str = format_poster_count(entry.file_count);
        let micro = match entry.kind {
            EntryKind::SzvdBase => {
                format!(
                    "{files_str} FILES · {} KiB CHUNKS",
                    (entry.chunk_size / 1024).max(1)
                )
            }
            EntryKind::SzvdDelta => format!("DELTA OVERLAY · {files_str} FILES"),
            EntryKind::LooseDir => format!("LOOSE FOLDER · {files_str} FILES"),
        };
        let micro_galley =
            egui::WidgetText::from(theme::text_mono_caption(micro).color(cp.text_muted))
                .into_galley(
                    ui,
                    Some(egui::TextWrapMode::Truncate),
                    max_text_w,
                    egui::TextStyle::Monospace,
                );
        painter.galley(
            Pos2::new(
                crest_rect.left() + pad_x,
                (crest_rect.bottom() - 16.0).max(sub_y + 16.0),
            ),
            micro_galley,
            cp.text_muted,
        );
    } else {
        // Compact list/inspect cover: crisp accent hairline + bold monogram initials.
        let bar_w = (crest_rect.width() * 0.28).clamp(10.0, 18.0);
        let accent_bar = Rect::from_min_size(
            Pos2::new(crest_rect.center().x - bar_w * 0.5, crest_rect.top() + 3.0),
            Vec2::new(bar_w, 2.0),
        );
        painter.rect_filled(accent_bar, CornerRadius::same(1), bright);

        let initials = title_initials(&entry.display_name);
        painter.text(
            Pos2::new(crest_rect.center().x, crest_rect.center().y + 2.0),
            egui::Align2::CENTER_CENTER,
            initials,
            FontId::proportional(theme::FONT_SIZE_CAPTION),
            cp.text_primary,
        );
    }

    // 5. Crisp top-right kind tag pill on medium/large covers.
    if rect.width() >= 90.0 {
        let tag_label = match entry.kind {
            EntryKind::SzvdBase => "SZVD",
            EntryKind::SzvdDelta => "DELTA",
            EntryKind::LooseDir => "LOOSE",
        };
        let tag_galley =
            egui::WidgetText::from(theme::text_badge(tag_label).strong().color(cp.text_primary))
                .into_galley(
                    ui,
                    Some(egui::TextWrapMode::Extend),
                    f32::INFINITY,
                    egui::TextStyle::Small,
                );
        let pill_size = tag_galley.size() + Vec2::new(10.0, 4.0);
        let pill_rect = Rect::from_min_size(
            Pos2::new(rect.right() - 8.0 - pill_size.x, rect.top() + 8.0),
            pill_size,
        );
        painter.rect(
            pill_rect,
            CornerRadius::same(4),
            cp.bg_canvas.gamma_multiply(0.86),
            Stroke::new(1.0, cp.border_subtle),
            egui::StrokeKind::Inside,
        );
        painter.galley(
            pill_rect.center() - tag_galley.size() * 0.5,
            tag_galley,
            cp.text_primary,
        );
    }

    // 6. Outer crisp border painted LAST (zero corner bleed).
    let outer_border = if palette.is_dark {
        palette.border_subtle
    } else {
        palette.border_hairline
    };
    painter.rect_stroke(
        rect,
        outer_radius,
        Stroke::new(1.0, outer_border),
        egui::StrokeKind::Inside,
    );
}

fn procedural_motif_index(entry: &LibraryEntry) -> usize {
    let mut hasher = blake3::Hasher::new();
    hasher.update(entry.display_name.as_bytes());
    hasher.update(entry.root_hash_hex.as_bytes());
    let digest = hasher.finalize();
    usize::from(digest.as_bytes()[0] % 4)
}

fn format_poster_count(n: u64) -> String {
    let s = n.to_string();
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, &b) in bytes.iter().enumerate() {
        if i > 0 && (bytes.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(b as char);
    }
    out
}

fn split_crest_title(name: &str) -> (String, String) {
    let words: Vec<&str> = name.split_whitespace().collect();
    match words.as_slice() {
        [] => ("NYXIA".to_string(), String::new()),
        [only] => (only.to_ascii_uppercase(), String::new()),
        [first, rest @ ..] => (
            first.to_ascii_uppercase(),
            rest.join(" ").to_ascii_uppercase(),
        ),
    }
}

fn regular_hexagon(center: Pos2, radius: f32) -> Vec<Pos2> {
    let dx = radius * 0.866_025_4;
    let dy = radius * 0.5;
    vec![
        Pos2::new(center.x, center.y - radius),
        Pos2::new(center.x + dx, center.y - dy),
        Pos2::new(center.x + dx, center.y + dy),
        Pos2::new(center.x, center.y + radius),
        Pos2::new(center.x - dx, center.y + dy),
        Pos2::new(center.x - dx, center.y - dy),
    ]
}

#[allow(clippy::too_many_arguments)]
fn paint_motif_diamond_hex(
    painter: &egui::Painter,
    bounds: Rect,
    center: Pos2,
    r: f32,
    well_deep: Color32,
    primary: Color32,
    bright: Color32,
    soft: Color32,
    is_large: bool,
) {
    let top = Pos2::new(center.x, center.y - r * 1.06);
    let right = Pos2::new(center.x + r * 0.96, center.y);
    let bottom = Pos2::new(center.x, center.y + r * 1.06);
    let left = Pos2::new(center.x - r * 0.96, center.y);

    // Four faceted diamond quadrants for tactile bevel depth.
    painter.add(egui::Shape::convex_polygon(
        vec![center, top, right],
        bright.gamma_multiply(0.46),
        Stroke::NONE,
    ));
    painter.add(egui::Shape::convex_polygon(
        vec![center, left, top],
        primary.gamma_multiply(0.32),
        Stroke::NONE,
    ));
    painter.add(egui::Shape::convex_polygon(
        vec![center, right, bottom],
        primary.gamma_multiply(0.28),
        Stroke::NONE,
    ));
    painter.add(egui::Shape::convex_polygon(
        vec![center, bottom, left],
        well_deep.lerp_to_gamma(primary, 0.24),
        Stroke::NONE,
    ));
    painter.add(egui::Shape::closed_line(
        vec![top, right, bottom, left],
        Stroke::new(1.0, bright.gamma_multiply(0.48)),
    ));

    // Nested hexagon core.
    let outer_hex = regular_hexagon(center, r * 0.44);
    painter.add(egui::Shape::convex_polygon(
        outer_hex,
        well_deep.lerp_to_gamma(primary, 0.14),
        Stroke::new(if is_large { 1.4 } else { 1.0 }, bright),
    ));
    let inner_hex = regular_hexagon(center, r * 0.27);
    painter.add(egui::Shape::closed_line(
        inner_hex,
        Stroke::new(1.0, soft.gamma_multiply(0.55)),
    ));

    // Subtle geometric horizon polylines along the bottom of the art well.
    if is_large {
        let base_y = bounds.bottom() - 12.0;
        let w = bounds.width();
        let x0 = bounds.left();
        let ridge_a = vec![
            Pos2::new(x0, base_y + 4.0),
            Pos2::new(x0 + w * 0.20, base_y - 10.0),
            Pos2::new(x0 + w * 0.36, base_y + 2.0),
            Pos2::new(x0 + w * 0.56, base_y - 16.0),
            Pos2::new(x0 + w * 0.72, base_y - 4.0),
            Pos2::new(x0 + w * 0.88, base_y - 18.0),
            Pos2::new(bounds.right(), base_y - 6.0),
        ];
        painter.add(egui::Shape::line(
            ridge_a,
            Stroke::new(1.1, bright.gamma_multiply(0.50)),
        ));
        let ridge_b = vec![
            Pos2::new(x0, base_y + 9.0),
            Pos2::new(x0 + w * 0.28, base_y - 2.0),
            Pos2::new(x0 + w * 0.52, base_y + 6.0),
            Pos2::new(x0 + w * 0.78, base_y - 6.0),
            Pos2::new(bounds.right(), base_y + 3.0),
        ];
        painter.add(egui::Shape::line(
            ridge_b,
            Stroke::new(1.0, primary.gamma_multiply(0.28)),
        ));
    }
}

#[allow(clippy::too_many_arguments)]
fn paint_motif_isometric_lattice(
    painter: &egui::Painter,
    center: Pos2,
    r: f32,
    well_deep: Color32,
    primary: Color32,
    bright: Color32,
    soft: Color32,
    is_large: bool,
) {
    // Outer wireframe isometric lattice.
    let outer = regular_hexagon(center, r * 1.04);
    let lattice_stroke = Stroke::new(1.0, bright.gamma_multiply(0.22));
    painter.add(egui::Shape::closed_line(outer.clone(), lattice_stroke));
    for i in 0..3 {
        painter.line_segment([outer[i], outer[i + 3]], lattice_stroke);
    }
    if is_large {
        let mid_wire = regular_hexagon(center, r * 0.78);
        painter.add(egui::Shape::closed_line(
            mid_wire,
            Stroke::new(1.0, primary.gamma_multiply(0.20)),
        ));
    }

    // Core translucent hexagon + inner dark core.
    let main_hex = regular_hexagon(center, r * 0.56);
    painter.add(egui::Shape::convex_polygon(
        main_hex.clone(),
        primary.gamma_multiply(0.32),
        Stroke::new(if is_large { 1.6 } else { 1.1 }, bright),
    ));
    let core_hex = regular_hexagon(center, r * 0.31);
    painter.add(egui::Shape::convex_polygon(
        core_hex,
        well_deep,
        Stroke::new(1.0, soft.gamma_multiply(0.65)),
    ));

    // Glowing vertex nodes around the main hexagon.
    let node_r = if is_large { 2.3 } else { 1.3 };
    for pt in main_hex {
        painter.circle_filled(pt, node_r, soft);
    }
}

#[allow(clippy::too_many_arguments)]
fn paint_motif_faceted_prism(
    painter: &egui::Painter,
    bounds: Rect,
    center: Pos2,
    r: f32,
    well_deep: Color32,
    primary: Color32,
    bright: Color32,
    soft: Color32,
    is_large: bool,
) {
    // Perspective floor grid lines behind the lower half of the prism.
    if is_large {
        let floor_col = primary.gamma_multiply(0.24);
        let floor_stroke = Stroke::new(1.0, floor_col);
        let horizon_y = center.y + r * 0.38;
        for step in 0..4 {
            let frac = step as f32 / 3.0;
            let y = horizon_y + (bounds.bottom() - horizon_y) * (frac * frac * 0.85 + 0.08);
            painter.line_segment(
                [Pos2::new(bounds.left(), y), Pos2::new(bounds.right(), y)],
                floor_stroke,
            );
        }
        let vanish = Pos2::new(center.x, center.y + r * 0.05);
        for i in 0..5 {
            let bx = bounds.left() + bounds.width() * (i as f32 / 4.0);
            let start = Pos2::new(vanish.x + (bx - vanish.x) * 0.35, horizon_y);
            painter.line_segment([start, Pos2::new(bx, bounds.bottom())], floor_stroke);
        }
    }

    // Tall 4-facet diamond prism.
    let top = Pos2::new(center.x, center.y - r * 1.12);
    let right = Pos2::new(center.x + r * 0.66, center.y - r * 0.04);
    let bottom = Pos2::new(center.x, center.y + r * 1.02);
    let left = Pos2::new(center.x - r * 0.66, center.y - r * 0.04);
    let mid = Pos2::new(center.x, center.y - r * 0.04);

    painter.add(egui::Shape::convex_polygon(
        vec![mid, top, right],
        bright.gamma_multiply(0.56),
        Stroke::NONE,
    ));
    painter.add(egui::Shape::convex_polygon(
        vec![mid, left, top],
        primary.gamma_multiply(0.42),
        Stroke::NONE,
    ));
    painter.add(egui::Shape::convex_polygon(
        vec![mid, right, bottom],
        well_deep.lerp_to_gamma(primary, 0.42),
        Stroke::NONE,
    ));
    painter.add(egui::Shape::convex_polygon(
        vec![mid, bottom, left],
        well_deep.lerp_to_gamma(primary, 0.22),
        Stroke::NONE,
    ));
    painter.add(egui::Shape::closed_line(
        vec![top, right, bottom, left],
        Stroke::new(if is_large { 1.4 } else { 1.0 }, bright),
    ));
    painter.line_segment([left, right], Stroke::new(1.0, soft.gamma_multiply(0.45)));
    painter.line_segment([top, bottom], Stroke::new(1.0, soft.gamma_multiply(0.32)));
}

#[allow(clippy::too_many_arguments)]
fn paint_motif_concentric_target(
    painter: &egui::Painter,
    center: Pos2,
    r: f32,
    well_deep: Color32,
    primary: Color32,
    bright: Color32,
    soft: Color32,
    is_large: bool,
) {
    // Precision concentric rings + cardinal cross ticks.
    painter.circle_stroke(
        center,
        r * 0.94,
        Stroke::new(1.0, bright.gamma_multiply(0.22)),
    );
    painter.circle_stroke(
        center,
        r * 0.72,
        Stroke::new(1.0, primary.gamma_multiply(0.28)),
    );
    painter.circle_stroke(
        center,
        r * 0.50,
        Stroke::new(1.0, bright.gamma_multiply(0.34)),
    );

    if is_large {
        let tick_stroke = Stroke::new(1.0, bright.gamma_multiply(0.35));
        for i in 0..4 {
            let ang = (i as f32) * (TAU / 4.0);
            let dir = Vec2::new(ang.cos(), ang.sin());
            painter.line_segment(
                [center + dir * (r * 0.84), center + dir * (r * 1.06)],
                tick_stroke,
            );
        }
    }

    // Partial bright sweep arc on upper-right quadrant.
    let arc_r = r * 0.94;
    let arc_steps = 18;
    let start_ang = -TAU * 0.25;
    let span = TAU * 0.30;
    let mut arc_pts = Vec::with_capacity(arc_steps + 1);
    for i in 0..=arc_steps {
        let ang = start_ang + span * (i as f32 / arc_steps as f32);
        arc_pts.push(Pos2::new(
            center.x + arc_r * ang.cos(),
            center.y + arc_r * ang.sin(),
        ));
    }
    painter.add(egui::Shape::line(
        arc_pts,
        Stroke::new(if is_large { 2.0 } else { 1.3 }, bright),
    ));

    // Nested center hexagon + focus dot.
    let outer_hex = regular_hexagon(center, r * 0.38);
    painter.add(egui::Shape::convex_polygon(
        outer_hex,
        primary.gamma_multiply(0.32),
        Stroke::new(if is_large { 1.4 } else { 1.0 }, bright),
    ));
    let inner_hex = regular_hexagon(center, r * 0.22);
    painter.add(egui::Shape::convex_polygon(
        inner_hex,
        well_deep,
        Stroke::new(1.0, soft.gamma_multiply(0.65)),
    ));
    painter.circle_filled(center, if is_large { 2.4 } else { 1.5 }, soft);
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
        .corner_radius(CornerRadius::same(7))
        .paint_at(ui, inner);

    ui.painter().rect_stroke(
        rect,
        CornerRadius::same(8),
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

    #[test]
    fn parse_shell_visuals_default_display_name_handles_entities_and_rejects_ms_resource() {
        let xml = r#"<Game><ShellVisuals DefaultDisplayName="Sample &amp; Homebrew Quest &apos;II&apos;" Square150x150Logo="a.png"/></Game>"#;
        assert_eq!(
            parse_shell_visuals_default_display_name(xml).as_deref(),
            Some("Sample & Homebrew Quest 'II'")
        );
        let lower_xml = r#"<game><shellvisuals defaultdisplayname='Synthetic Drift' /></game>"#;
        assert_eq!(
            parse_shell_visuals_default_display_name(lower_xml).as_deref(),
            Some("Synthetic Drift")
        );
        let ms_res =
            r#"<Game><ShellVisuals DefaultDisplayName="ms-resource:DisplayName" /></Game>"#;
        assert!(parse_shell_visuals_default_display_name(ms_res).is_none());
        let ms_res_upper =
            r#"<Game><ShellVisuals DefaultDisplayName="  MS-RESOURCE://Title/Name  " /></Game>"#;
        assert!(parse_shell_visuals_default_display_name(ms_res_upper).is_none());
        let blank = r#"<Game><ShellVisuals DefaultDisplayName="   " /></Game>"#;
        assert!(parse_shell_visuals_default_display_name(blank).is_none());
        let missing = r#"<Game><ShellVisuals StoreLogo="logo.png" /></Game>"#;
        assert!(parse_shell_visuals_default_display_name(missing).is_none());
    }

    #[test]
    fn extract_default_display_name_from_vfs_reads_root_and_nested_config() {
        let root = std::env::temp_dir().join(format!(
            "nyxia-display-name-vfs-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        let nested = root.join("Content");
        fs::create_dir_all(&nested).unwrap();
        fs::write(
            nested.join("MicrosoftGame.config"),
            br#"<Game><ShellVisuals DefaultDisplayName="Nested Homebrew" /></Game>"#,
        )
        .unwrap();

        let vfs = LooseDirVfs::open(&root).unwrap();
        assert_eq!(
            extract_default_display_name_from_vfs(&vfs).as_deref(),
            Some("Nested Homebrew")
        );

        // Root config takes priority when present.
        fs::write(
            root.join("MicrosoftGame.config"),
            br#"<Game><ShellVisuals DefaultDisplayName="Root Homebrew" /></Game>"#,
        )
        .unwrap();
        let vfs2 = LooseDirVfs::open(&root).unwrap();
        assert_eq!(
            extract_default_display_name_from_vfs(&vfs2).as_deref(),
            Some("Root Homebrew")
        );

        let _ = fs::remove_dir_all(&root);
    }
}
