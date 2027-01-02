//! Portable configuration management for `nyxia-config.json`.
//!
//! Resolves configuration right beside the running executable (with a cwd
//! fallback) so Nyxia stays a zero-installer, zero-registry portable app.

use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::input_mapping::InputMapping;
use crate::perf_hud::PerfOverlayLevel;
use crate::theme::ThemeId;
use crate::upscale::{FrameCapMode, UpscalerBackend, UpscalerQuality};

/// Current portable configuration schema version.
pub const CONFIG_VERSION: u32 = 1;
/// Portable configuration filename stored beside the executable.
pub const CONFIG_FILENAME: &str = "nyxia-config.json";

const fn default_true() -> bool {
    true
}

const fn default_sharpness() -> f32 {
    0.35
}

const fn default_window_width() -> f32 {
    1280.0
}

const fn default_window_height() -> f32 {
    720.0
}

const fn default_volume() -> f32 {
    1.0
}

fn default_user_gamertag() -> String {
    nyxia_hle::DEFAULT_USER_GAMERTAG.to_string()
}

const fn default_user_xuid() -> u64 {
    nyxia_hle::DEFAULT_USER_XUID
}

/// Persistent offline Xbox/GDK local user profile served to guest titles.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct UserProfileConfig {
    /// Display gamertag returned by `XUserGetGamertag` (sanitized to <= 32 UTF-8 bytes).
    #[serde(default = "default_user_gamertag")]
    pub gamertag: String,
    /// Synthetic offline XUID (`0` normalizes to [`nyxia_hle::DEFAULT_USER_XUID`]).
    #[serde(default = "default_user_xuid")]
    pub xuid: u64,
}

impl Default for UserProfileConfig {
    fn default() -> Self {
        Self {
            gamertag: default_user_gamertag(),
            xuid: default_user_xuid(),
        }
    }
}

impl UserProfileConfig {
    /// Normalize gamertag and XUID through the shared `nyxia-hle` sanitizer.
    pub fn normalize(&mut self) {
        self.gamertag = nyxia_hle::sanitize_user_gamertag(&self.gamertag);
        if self.xuid == 0 {
            self.xuid = nyxia_hle::DEFAULT_USER_XUID;
        }
    }
}

/// Default immutable save slot identifier.
pub const DEFAULT_SAVE_SLOT_ID: &str = "default";
/// Default human-readable save slot label.
pub const DEFAULT_SAVE_SLOT_LABEL: &str = "Default";
/// Maximum byte length of a save slot identifier (`[a-z0-9_-]{1,32}`).
pub const MAX_SAVE_SLOT_ID_LEN: usize = 32;
/// Maximum byte length of a save slot display label.
pub const MAX_SAVE_SLOT_LABEL_LEN: usize = 64;

fn default_save_slot_id() -> String {
    DEFAULT_SAVE_SLOT_ID.to_string()
}

fn default_save_slots() -> Vec<SaveSlotEntry> {
    vec![SaveSlotEntry::default_slot()]
}

/// Returns `true` when `id` is a valid immutable save slot identifier:
/// lowercase ASCII `[a-z0-9_-]{1,32}` and not a reserved Windows device name.
#[must_use]
pub fn is_valid_save_slot_id(id: &str) -> bool {
    if id.is_empty() || id.len() > MAX_SAVE_SLOT_ID_LEN {
        return false;
    }
    if !id
        .bytes()
        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'_' | b'-'))
    {
        return false;
    }
    !matches!(
        id,
        "con"
            | "prn"
            | "aux"
            | "nul"
            | "com1"
            | "com2"
            | "com3"
            | "com4"
            | "com5"
            | "com6"
            | "com7"
            | "com8"
            | "com9"
            | "lpt1"
            | "lpt2"
            | "lpt3"
            | "lpt4"
            | "lpt5"
            | "lpt6"
            | "lpt7"
            | "lpt8"
            | "lpt9"
    )
}

/// Sanitize a user-provided save slot display label (trimmed, single-line,
/// bounded to [`MAX_SAVE_SLOT_LABEL_LEN`] bytes on a UTF-8 char boundary).
#[must_use]
pub fn sanitize_save_slot_label(raw: &str) -> String {
    let cleaned: String = raw
        .chars()
        .filter(|c| !c.is_control())
        .collect::<String>()
        .trim()
        .to_string();
    if cleaned.len() <= MAX_SAVE_SLOT_LABEL_LEN {
        return cleaned;
    }
    let mut end = MAX_SAVE_SLOT_LABEL_LEN;
    while end > 0 && !cleaned.is_char_boundary(end) {
        end -= 1;
    }
    cleaned[..end].trim_end().to_string()
}

/// Named save slot entry with an immutable directory ID and editable display label.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SaveSlotEntry {
    /// Immutable lowercase ASCII directory identifier (`[a-z0-9_-]{1,32}`).
    pub id: String,
    /// Editable human-readable label displayed in the launcher UI.
    pub label: String,
}

/// Alias for [`SaveSlotEntry`] matching config naming conventions.
#[allow(dead_code)]
pub type SaveSlotConfig = SaveSlotEntry;

impl SaveSlotEntry {
    /// Construct the built-in default save slot (`"default"` / `"Default"`).
    #[must_use]
    pub fn default_slot() -> Self {
        Self {
            id: DEFAULT_SAVE_SLOT_ID.to_string(),
            label: DEFAULT_SAVE_SLOT_LABEL.to_string(),
        }
    }
}

/// Persistent game save storage and named save slot configuration in `nyxia-config.json`.
///
/// Resolved via [`crate::save_slots`] (precedence: `--save-dir` > `NYXIA_SAVE_DIR` >
/// `game_saves` config > platform default) across the Settings UI, Save Manager,
/// launcher sessions, and CLI/boot-probe paths.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct GameSaveConfig {
    /// Enable persistent host save storage (`XGameSave` + writable console drives).
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Optional custom save storage root directory (overridden by `--save-dir` and `NYXIA_SAVE_DIR`).
    pub custom_root: Option<PathBuf>,
    /// Configured save slots (normalized to valid, unique IDs; never empty).
    #[serde(default = "default_save_slots")]
    pub slots: Vec<SaveSlotEntry>,
    /// Active save slot ID used on launch (normalized to an existing slot ID).
    #[serde(default = "default_save_slot_id")]
    pub active_slot_id: String,
}

impl Default for GameSaveConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            custom_root: None,
            slots: default_save_slots(),
            active_slot_id: default_save_slot_id(),
        }
    }
}

impl GameSaveConfig {
    /// Normalize custom root, slot list, labels, and active slot selection.
    pub fn normalize(&mut self) {
        self.custom_root = self.custom_root.take().and_then(|path| {
            if path.as_os_str().is_empty() {
                return None;
            }
            if let Some(s) = path.to_str() {
                let trimmed = s.trim();
                if trimmed.is_empty() {
                    None
                } else {
                    Some(PathBuf::from(trimmed))
                }
            } else {
                Some(path)
            }
        });

        let mut seen = std::collections::BTreeSet::new();
        let mut normalized_slots = Vec::with_capacity(self.slots.len());
        for slot in self.slots.drain(..) {
            if !is_valid_save_slot_id(&slot.id) || !seen.insert(slot.id.clone()) {
                continue;
            }
            let mut label = sanitize_save_slot_label(&slot.label);
            if label.is_empty() {
                label = if slot.id == DEFAULT_SAVE_SLOT_ID {
                    DEFAULT_SAVE_SLOT_LABEL.to_string()
                } else {
                    slot.id.clone()
                };
            }
            normalized_slots.push(SaveSlotEntry { id: slot.id, label });
        }
        if normalized_slots.is_empty() {
            normalized_slots.push(SaveSlotEntry::default_slot());
        }
        self.slots = normalized_slots;

        let trimmed_active = self.active_slot_id.trim();
        if self.slots.iter().any(|s| s.id == trimmed_active) {
            if self.active_slot_id != trimmed_active {
                self.active_slot_id = trimmed_active.to_string();
            }
        } else if self.slots.iter().any(|s| s.id == DEFAULT_SAVE_SLOT_ID) {
            self.active_slot_id = DEFAULT_SAVE_SLOT_ID.to_string();
        } else {
            self.active_slot_id = self.slots[0].id.clone();
        }
    }
}

/// Configurable shortcut to release mouse capture inside the game window.
///
/// Note: `Shift+Tab` always opens the overlay and releases mouse capture regardless of this setting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum MouseReleaseShortcut {
    #[default]
    CtrlAlt,
    F10,
    ScrollLock,
}

impl MouseReleaseShortcut {
    /// All supported release shortcuts.
    pub const ALL: [Self; 3] = [Self::CtrlAlt, Self::F10, Self::ScrollLock];

    /// Short human-readable label for UI selectors.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::CtrlAlt => "Ctrl+Alt",
            Self::F10 => "F10",
            Self::ScrollLock => "Scroll Lock",
        }
    }
}

/// Persistent preferences for the chrome-free pop-out game window.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GameWindowConfig {
    /// Last saved outer window X coordinate in logical points.
    pub pos_x: Option<f32>,
    /// Last saved outer window Y coordinate in logical points.
    pub pos_y: Option<f32>,
    /// Last saved inner window width in logical points.
    #[serde(default = "default_window_width")]
    pub width: f32,
    /// Last saved inner window height in logical points.
    #[serde(default = "default_window_height")]
    pub height: f32,
    /// Launch or toggle in borderless fullscreen mode.
    pub borderless_fullscreen: bool,
    /// Keep the pop-out game window above other desktop windows.
    pub always_on_top: bool,
    /// Preserve guest aspect ratio with pure-black letterboxing.
    #[serde(default = "default_true")]
    pub preserve_aspect_ratio: bool,
    /// Active `F3` performance HUD tier.
    pub perf_overlay: PerfOverlayLevel,
    /// Master host audio gain (`0.0..=1.0`).
    #[serde(default = "default_volume")]
    pub audio_volume: f32,
    /// Host audio mute state.
    pub audio_muted: bool,
    /// Enable click-to-capture mouse lock while gameplay is focused.
    pub mouse_capture: bool,
    /// Configurable shortcut to release mouse capture.
    pub mouse_release_shortcut: MouseReleaseShortcut,
    /// Optional custom screenshot output directory (defaults to portable `screenshots/`).
    pub screenshots_dir: Option<PathBuf>,
    /// Present directly via a GPU-resident native Vulkan swapchain on Windows when supported.
    #[serde(default = "default_true")]
    pub native_vulkan_present: bool,
    /// Show the live in-game shader/pipeline compilation pill. The startup progress screen is
    /// unconditional and ignores this setting.
    #[serde(default = "default_true")]
    pub show_compilation_indicator: bool,
    /// Configurable title-neutral keyboard-to-gamepad input mapping and preset.
    #[serde(default)]
    pub input_mapping: InputMapping,
}

impl Default for GameWindowConfig {
    fn default() -> Self {
        Self {
            pos_x: None,
            pos_y: None,
            width: default_window_width(),
            height: default_window_height(),
            borderless_fullscreen: false,
            always_on_top: false,
            preserve_aspect_ratio: true,
            perf_overlay: PerfOverlayLevel::default(),
            audio_volume: default_volume(),
            audio_muted: false,
            mouse_capture: false,
            mouse_release_shortcut: MouseReleaseShortcut::default(),
            screenshots_dir: None,
            native_vulkan_present: true,
            show_compilation_indicator: true,
            input_mapping: InputMapping::default(),
        }
    }
}

impl GameWindowConfig {
    /// Clamp numeric values to sane desktop window and audio gain ranges.
    pub fn normalize(&mut self) {
        if !self.width.is_finite() {
            self.width = default_window_width();
        } else {
            self.width = self.width.clamp(560.0, 7680.0);
        }
        if !self.height.is_finite() {
            self.height = default_window_height();
        } else {
            self.height = self.height.clamp(360.0, 4320.0);
        }
        self.pos_x = self.pos_x.filter(|v| v.is_finite() && v.abs() <= 32768.0);
        self.pos_y = self.pos_y.filter(|v| v.is_finite() && v.abs() <= 32768.0);
        if !self.audio_volume.is_finite() {
            self.audio_volume = default_volume();
        } else {
            self.audio_volume = self.audio_volume.clamp(0.0, 1.0);
        }
        if let Some(dir) = &self.screenshots_dir
            && dir.as_os_str().is_empty()
        {
            self.screenshots_dir = None;
        }
        let _ = self.input_mapping.normalize(self.mouse_release_shortcut);
    }
}

/// Discord Rich Presence privacy and visibility mode persisted in `nyxia-config.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum DiscordPresenceMode {
    /// Publish the launcher card and running game's `DefaultDisplayName` (default).
    #[default]
    ShowTitle,
    /// Publish only the Nyxia launcher card; never emit a game title.
    NyxiaOnly,
    /// Disabled; clears any active presence and opens no Discord IPC connection.
    Off,
}

impl DiscordPresenceMode {
    /// All supported modes in Settings UI display order.
    pub const ALL: [Self; 3] = [Self::ShowTitle, Self::NyxiaOnly, Self::Off];

    /// Human-readable label shown in Settings.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::ShowTitle => "Show game title",
            Self::NyxiaOnly => "Show Nyxia only",
            Self::Off => "Off",
        }
    }
}

thread_local! {
    static CONFIG_PARSE_WARNINGS: std::cell::RefCell<Option<Vec<String>>> =
        const { std::cell::RefCell::new(None) };
}

fn push_config_warning(message: String) {
    eprintln!("[nyxia-config] warning: {message}");
    CONFIG_PARSE_WARNINGS.with(|slot| {
        if let Some(warnings) = slot.borrow_mut().as_mut() {
            warnings.push(message);
        }
    });
}

struct WarningCaptureGuard {
    previous: Option<Vec<String>>,
    active: bool,
}

impl WarningCaptureGuard {
    fn start() -> Self {
        let previous = CONFIG_PARSE_WARNINGS.with(|slot| slot.borrow_mut().replace(Vec::new()));
        Self {
            previous,
            active: true,
        }
    }

    fn finish(mut self) -> Vec<String> {
        self.active = false;
        let captured = CONFIG_PARSE_WARNINGS
            .with(|slot| std::mem::replace(&mut *slot.borrow_mut(), self.previous.take()));
        captured.unwrap_or_default()
    }
}

impl Drop for WarningCaptureGuard {
    fn drop(&mut self) {
        if self.active {
            let prev = self.previous.take();
            CONFIG_PARSE_WARNINGS.with(|slot| {
                *slot.borrow_mut() = prev;
            });
        }
    }
}

/// Console model reported to guest titles on the next launch, persisted in `nyxia-config.json`.
///
/// Defaults to [`Self::SeriesS`]. Unknown values in a config file fall back to [`Self::SeriesS`]
/// with a warning instead of discarding the rest of the file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize)]
pub enum ConsoleModelSetting {
    /// Xbox Series S (default).
    #[default]
    SeriesS,
    /// Xbox Series X.
    SeriesX,
}

impl ConsoleModelSetting {
    /// All supported console models in Settings UI display order.
    pub const ALL: [Self; 2] = [Self::SeriesS, Self::SeriesX];

    /// Short human-readable label shown in Settings.
    #[must_use]
    pub const fn label(self) -> &'static str {
        self.to_hle().label()
    }

    /// Convert to [`nyxia_hle::console_model::ConsoleModel`].
    #[must_use]
    pub const fn to_hle(self) -> nyxia_hle::console_model::ConsoleModel {
        match self {
            Self::SeriesX => nyxia_hle::console_model::ConsoleModel::SeriesX,
            Self::SeriesS => nyxia_hle::console_model::ConsoleModel::SeriesS,
        }
    }

    /// Parse a persisted config value using the shared `nyxia-hle` parser.
    #[must_use]
    pub fn parse_config_str(raw: &str) -> Option<Self> {
        match nyxia_hle::console_model::ConsoleModel::parse_setting(raw)? {
            nyxia_hle::console_model::ConsoleModel::SeriesX => Some(Self::SeriesX),
            nyxia_hle::console_model::ConsoleModel::SeriesS => Some(Self::SeriesS),
        }
    }
}

impl<'de> Deserialize<'de> for ConsoleModelSetting {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let value = serde_json::Value::deserialize(deserializer)?;
        match value.as_str().and_then(Self::parse_config_str) {
            Some(model) => Ok(model),
            None => {
                push_config_warning(
                    "Unknown console_model in nyxia-config.json; falling back to Xbox Series S."
                        .to_string(),
                );
                Ok(Self::default())
            }
        }
    }
}

/// Library display layout mode (`List` or `Grid`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum LibraryViewMode {
    #[default]
    List,
    Grid,
}

/// Persistent portable configuration for `nyxia-app`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct NyxiaConfig {
    /// Configuration schema version.
    pub version: u32,
    /// Configured library directories scanned for `.szvd` archives and loose titles.
    pub library_dirs: Vec<PathBuf>,
    /// Individual `.szvd` archives explicitly added to the library.
    pub library_files: Vec<PathBuf>,
    /// Active Dark or Light UI color theme preset.
    pub theme: ThemeId,
    /// Game Library display layout (`List` or `Grid`).
    #[serde(default)]
    pub library_view: LibraryViewMode,
    /// Allow user-triggered online cover art fetches (SteamGridDB / Steam Store).
    #[serde(default = "default_true")]
    pub allow_online_art: bool,
    /// Optional SteamGridDB API key for higher-resolution cover grids.
    pub steamgriddb_api_key: String,
    /// Default `.szvd` chunk size in KiB (`64`, `128`, or `256`).
    pub default_chunk_kib: u32,
    /// Default Zstd compression level (`1..=19`).
    pub default_zstd_level: i32,
    /// Default worker thread count (`1..=256`).
    pub default_threads: usize,
    /// Align `.szvd` chunk payloads to 4 KiB boundaries by default.
    pub align_4k: bool,
    /// Preferred Vulkan physical device index.
    pub selected_device: usize,
    /// Enable Vulkan validation layers for GUI-launched sessions (off by default for performance).
    #[serde(default)]
    pub vulkan_validation: bool,
    /// Selected upscaling backend preset (currently used only by the 3D demo
    /// and Capability Bench; live title sessions do not use the upscaler yet,
    /// and FSR selections currently run Nyxia's own built-in filter).
    #[serde(default)]
    pub upscaler_backend: UpscalerBackend,
    /// Selected upscaling quality preset (3D demo and Capability Bench only;
    /// not used by live title sessions yet).
    #[serde(default)]
    pub upscaler_quality: UpscalerQuality,
    /// Contrast-preserving sharpness (`0.0..=1.0`) for Nyxia's built-in filter
    /// in the 3D demo and Capability Bench.
    #[serde(default = "default_sharpness")]
    pub upscaler_sharpness: f32,
    /// Saved frame generation preference for future FidelityFX SDK wiring (not
    /// yet used by live title sessions).
    #[serde(default)]
    pub frame_gen_enabled: bool,
    /// Interactive viewport frame-pacing mode.
    #[serde(default)]
    pub frame_cap_mode: FrameCapMode,
    /// Automatically check GitHub Releases for updates on GUI startup.
    #[serde(default = "default_true")]
    pub check_updates_on_startup: bool,
    /// Include pre-release builds (alpha/beta) when checking for updates.
    #[serde(default = "default_true")]
    pub include_prereleases: bool,
    /// Persist compiled SPIR-V shaders and Vulkan pipeline cache across sessions.
    #[serde(default = "default_true")]
    pub shader_cache_enabled: bool,
    /// Release tag dismissed from the top update reminder banner.
    #[serde(default)]
    pub dismissed_update_tag: Option<String>,
    /// Persistent pop-out game window, HUD, audio, and screenshot settings.
    #[serde(default)]
    pub game_window: GameWindowConfig,
    /// Configurable offline Xbox/GDK local user profile.
    #[serde(default)]
    pub user_profile: UserProfileConfig,
    /// Persistent game save storage root and named save slot configuration.
    #[serde(default)]
    pub game_saves: GameSaveConfig,
    /// Discord Rich Presence mode (`ShowTitle`, `NyxiaOnly`, or `Off`).
    #[serde(default)]
    pub discord_presence: DiscordPresenceMode,
    /// Console model reported to titles on the next launch (`SeriesS` or `SeriesX`).
    #[serde(default)]
    pub console_model: ConsoleModelSetting,
}

impl Default for NyxiaConfig {
    fn default() -> Self {
        Self {
            version: CONFIG_VERSION,
            library_dirs: Vec::new(),
            library_files: Vec::new(),
            theme: ThemeId::default(),
            library_view: LibraryViewMode::default(),
            allow_online_art: true,
            steamgriddb_api_key: String::new(),
            default_chunk_kib: 128,
            default_zstd_level: 3,
            default_threads: default_thread_count(),
            align_4k: false,
            selected_device: 0,
            vulkan_validation: false,
            upscaler_backend: UpscalerBackend::default(),
            upscaler_quality: UpscalerQuality::default(),
            upscaler_sharpness: default_sharpness(),
            frame_gen_enabled: false,
            frame_cap_mode: FrameCapMode::default(),
            check_updates_on_startup: true,
            include_prereleases: true,
            shader_cache_enabled: true,
            dismissed_update_tag: None,
            game_window: GameWindowConfig::default(),
            user_profile: UserProfileConfig::default(),
            game_saves: GameSaveConfig::default(),
            discord_presence: DiscordPresenceMode::default(),
            console_model: ConsoleModelSetting::default(),
        }
    }
}

impl NyxiaConfig {
    /// Clamp numeric settings to valid `.szvd` / host ranges.
    pub fn normalize(&mut self) {
        if self.version == 0 {
            self.version = CONFIG_VERSION;
        }
        if !matches!(self.default_chunk_kib, 64 | 128 | 256) {
            self.default_chunk_kib = 128;
        }
        self.default_zstd_level = self.default_zstd_level.clamp(1, 19);
        self.default_threads = self.default_threads.clamp(1, nyxia_vfs::MAX_THREADS);
        if !self.upscaler_sharpness.is_finite() {
            self.upscaler_sharpness = default_sharpness();
        } else {
            self.upscaler_sharpness = self.upscaler_sharpness.clamp(0.0, 1.0);
        }
        self.dismissed_update_tag = self
            .dismissed_update_tag
            .take()
            .map(|tag| tag.trim().to_string())
            .filter(|tag| !tag.is_empty());
        self.game_window.normalize();
        self.user_profile.normalize();
        self.game_saves.normalize();
    }
}

/// Default worker thread count based on host CPU parallelism.
#[must_use]
pub fn default_thread_count() -> usize {
    std::thread::available_parallelism()
        .map_or(4, |n| n.get())
        .clamp(1, nyxia_vfs::MAX_THREADS)
}

/// Status of the portable `nyxia-config.json` backing file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConfigStorageStatus {
    /// Loaded from an existing portable config file beside the executable.
    PortableLoaded(PathBuf),
    /// No config existed yet; will write beside the executable when saved.
    PortableNew(PathBuf),
    /// Config path could not be read or written; running with in-memory defaults.
    InMemoryFallback { path: PathBuf, reason: String },
}

impl ConfigStorageStatus {
    /// Display path associated with this configuration.
    #[must_use]
    pub fn path(&self) -> &Path {
        match self {
            Self::PortableLoaded(p)
            | Self::PortableNew(p)
            | Self::InMemoryFallback { path: p, .. } => p,
        }
    }

    /// Short human-readable badge text describing portable persistence state.
    #[must_use]
    pub fn summary_label(&self) -> &'static str {
        match self {
            Self::PortableLoaded(_) => "Portable · loaded",
            Self::PortableNew(_) => "Portable · ready",
            Self::InMemoryFallback { .. } => "In-memory fallback",
        }
    }
}

/// Resolve `nyxia-config.json` right beside `std::env::current_exe()`, falling
/// back to the current working directory if the executable directory is unavailable.
#[must_use]
pub fn resolve_portable_config_path() -> PathBuf {
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        return dir.join(CONFIG_FILENAME);
    }
    std::env::current_dir().map_or_else(
        |_| PathBuf::from(CONFIG_FILENAME),
        |cwd| cwd.join(CONFIG_FILENAME),
    )
}

/// Parse `nyxia-config.json` text and return any non-fatal fallback warnings emitted during load.
pub fn parse_config_json_with_warnings(
    raw: &str,
) -> Result<(NyxiaConfig, Vec<String>), serde_json::Error> {
    let guard = WarningCaptureGuard::start();
    let parsed = serde_json::from_str::<NyxiaConfig>(raw);
    let warnings = guard.finish();
    parsed.map(|mut cfg| {
        cfg.normalize();
        (cfg, warnings)
    })
}

/// Load `nyxia-config.json` from `path`, returning normalized defaults if absent
/// or unreadable, together with any non-fatal fallback warnings.
#[must_use]
pub fn load_config_with_warnings(path: &Path) -> (NyxiaConfig, ConfigStorageStatus, Vec<String>) {
    if !path.exists() {
        return (
            NyxiaConfig::default(),
            ConfigStorageStatus::PortableNew(path.to_path_buf()),
            Vec::new(),
        );
    }

    match fs::read_to_string(path) {
        Ok(raw) => match parse_config_json_with_warnings(&raw) {
            Ok((cfg, warnings)) => (
                cfg,
                ConfigStorageStatus::PortableLoaded(path.to_path_buf()),
                warnings,
            ),
            Err(err) => (
                NyxiaConfig::default(),
                ConfigStorageStatus::InMemoryFallback {
                    path: path.to_path_buf(),
                    reason: format!("invalid JSON: {err}"),
                },
                Vec::new(),
            ),
        },
        Err(err) => (
            NyxiaConfig::default(),
            ConfigStorageStatus::InMemoryFallback {
                path: path.to_path_buf(),
                reason: format!("read failed: {err}"),
            },
            Vec::new(),
        ),
    }
}

/// Load `nyxia-config.json` from `path`, returning normalized defaults if absent
/// or unreadable.
#[must_use]
pub fn load_config(path: &Path) -> (NyxiaConfig, ConfigStorageStatus) {
    let (cfg, status, _warnings) = load_config_with_warnings(path);
    (cfg, status)
}

/// Persist `cfg` to `path` as pretty-printed JSON via a temp file + rename.
pub fn save_config(path: &Path, cfg: &NyxiaConfig) -> Result<(), String> {
    let mut normalized = cfg.clone();
    normalized.normalize();
    let json = serde_json::to_string_pretty(&normalized)
        .map_err(|e| format!("Failed to serialize configuration: {e}"))?;
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|e| format!("Failed to create {}: {e}", parent.display()))?;
    }
    let tmp_path = path.with_extension("json.tmp");
    fs::write(&tmp_path, format!("{json}\n"))
        .map_err(|e| format!("Failed to write {}: {e}", tmp_path.display()))?;
    if let Err(err) = fs::rename(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(format!("Failed to replace {}: {err}", path.display()));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_config_path(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "nyxia-app-config-test-{}-{name}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp test dir");
        dir.join(CONFIG_FILENAME)
    }

    #[test]
    fn round_trip_preserves_fields() {
        let path = temp_config_path("roundtrip");
        let cfg = NyxiaConfig {
            version: CONFIG_VERSION,
            library_dirs: vec![PathBuf::from("./library"), PathBuf::from("./homebrew")],
            library_files: vec![PathBuf::from("./standalone/demo.szvd")],
            theme: ThemeId::EmeraldLight,
            library_view: LibraryViewMode::Grid,
            allow_online_art: false,
            steamgriddb_api_key: "test-key".to_string(),
            default_chunk_kib: 256,
            default_zstd_level: 6,
            default_threads: 8,
            align_4k: true,
            selected_device: 1,
            vulkan_validation: true,
            upscaler_backend: UpscalerBackend::Fsr315,
            upscaler_quality: UpscalerQuality::Balanced,
            upscaler_sharpness: 0.5,
            frame_gen_enabled: true,
            frame_cap_mode: FrameCapMode::Fps120,
            check_updates_on_startup: false,
            include_prereleases: false,
            shader_cache_enabled: false,
            dismissed_update_tag: Some("v0.2.0-alpha.1".to_string()),
            game_window: GameWindowConfig {
                pos_x: Some(120.0),
                pos_y: Some(80.0),
                width: 1440.0,
                height: 810.0,
                borderless_fullscreen: true,
                always_on_top: true,
                preserve_aspect_ratio: false,
                perf_overlay: PerfOverlayLevel::Developer,
                audio_volume: 0.65,
                audio_muted: true,
                mouse_capture: true,
                mouse_release_shortcut: MouseReleaseShortcut::F10,
                screenshots_dir: Some(PathBuf::from("./shots")),
                native_vulkan_present: false,
                show_compilation_indicator: false,
                input_mapping: crate::input_mapping::InputMapping::pc_action(),
            },
            user_profile: UserProfileConfig {
                gamertag: "Custom Tag".to_string(),
                xuid: 0x0009_0000_0000_0042,
            },
            game_saves: GameSaveConfig {
                enabled: false,
                custom_root: Some(PathBuf::from("./saves-custom")),
                slots: vec![
                    SaveSlotEntry::default_slot(),
                    SaveSlotEntry {
                        id: "slot-1".to_string(),
                        label: "Challenge Run".to_string(),
                    },
                ],
                active_slot_id: "slot-1".to_string(),
            },
            discord_presence: DiscordPresenceMode::NyxiaOnly,
            console_model: ConsoleModelSetting::SeriesX,
        };
        save_config(&path, &cfg).expect("save config");
        let (loaded, status) = load_config(&path);
        assert_eq!(loaded, cfg);
        assert_eq!(status, ConfigStorageStatus::PortableLoaded(path.clone()));
        let _ = fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn tolerates_unknown_and_missing_fields_and_normalizes() {
        let raw = r#"{
            "unknown_future_key": 42,
            "default_chunk_kib": 999,
            "default_zstd_level": 99,
            "dismissed_update_tag": "   "
        }"#;
        let mut cfg: NyxiaConfig = serde_json::from_str(raw).expect("parse partial json");
        cfg.normalize();
        assert_eq!(cfg.version, CONFIG_VERSION);
        assert_eq!(cfg.theme, ThemeId::EmeraldDark);
        assert!(cfg.library_files.is_empty());
        assert!(cfg.allow_online_art);
        assert!(!cfg.vulkan_validation);
        assert!(cfg.check_updates_on_startup);
        assert!(cfg.include_prereleases);
        assert!(cfg.shader_cache_enabled);
        assert_eq!(cfg.dismissed_update_tag, None);
        assert_eq!(cfg.default_chunk_kib, 128);
        assert_eq!(cfg.default_zstd_level, 19);
        assert!(cfg.default_threads >= 1);
    }

    #[test]
    fn show_compilation_indicator_defaults_true_and_round_trips() {
        assert!(GameWindowConfig::default().show_compilation_indicator);
        // Legacy configs without the key default to enabled.
        let legacy: NyxiaConfig =
            serde_json::from_str(r#"{"version":1,"game_window":{"width":1280.0}}"#)
                .expect("parse legacy game_window");
        assert!(legacy.game_window.show_compilation_indicator);

        let mut cfg = NyxiaConfig::default();
        cfg.game_window.show_compilation_indicator = false;
        let json = serde_json::to_string(&cfg).expect("serialize");
        assert!(json.contains("\"show_compilation_indicator\":false"));
        let back: NyxiaConfig = serde_json::from_str(&json).expect("deserialize");
        assert!(!back.game_window.show_compilation_indicator);
        assert_eq!(back, cfg);
    }

    #[test]
    fn missing_file_returns_portable_new_defaults() {
        let path = std::env::temp_dir()
            .join(format!("nyxia-missing-{}", std::process::id()))
            .join(CONFIG_FILENAME);
        let (cfg, status) = load_config(&path);
        assert_eq!(cfg.default_chunk_kib, 128);
        assert_eq!(status, ConfigStorageStatus::PortableNew(path));
    }

    #[test]
    fn resolve_portable_config_path_ends_with_expected_filename() {
        let p = resolve_portable_config_path();
        assert_eq!(
            p.file_name().and_then(|s| s.to_str()),
            Some(CONFIG_FILENAME)
        );
    }

    #[test]
    fn corrupt_json_returns_in_memory_fallback_with_reason_and_save_leaves_no_tmp() {
        let path = temp_config_path("corrupt");
        fs::write(&path, "{not valid json").expect("write corrupt config");
        let (cfg, status) = load_config(&path);
        assert_eq!(cfg.default_chunk_kib, 128);
        assert!(matches!(
            status,
            ConfigStorageStatus::InMemoryFallback { ref reason, .. } if reason.contains("invalid JSON")
        ));

        save_config(&path, &cfg).expect("atomic save overwrites corrupt file");
        assert!(!path.with_extension("json.tmp").exists());
        let (_reloaded, status_after) = load_config(&path);
        assert_eq!(
            status_after,
            ConfigStorageStatus::PortableLoaded(path.clone())
        );
        let _ = fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn game_window_config_normalizes_invalid_values_and_defaults_missing() {
        let mut cfg: NyxiaConfig =
            serde_json::from_str(r#"{"game_window":{"width":10.0,"audio_volume":5.0,"pos_x":999999.0,"screenshots_dir":""}}"#)
                .expect("parse partial game_window");
        cfg.normalize();
        assert_eq!(cfg.game_window.width, 560.0);
        assert_eq!(cfg.game_window.height, 720.0);
        assert_eq!(cfg.game_window.audio_volume, 1.0);
        assert_eq!(cfg.game_window.pos_x, None);
        assert_eq!(cfg.game_window.screenshots_dir, None);
        assert!(cfg.game_window.preserve_aspect_ratio);
        assert!(cfg.game_window.native_vulkan_present);
        assert!(cfg.game_window.show_compilation_indicator);
        assert_eq!(cfg.game_window.perf_overlay, PerfOverlayLevel::Off);

        // Old config JSON with no `game_window` key loads cleanly.
        let old: NyxiaConfig = serde_json::from_str(r#"{"version":1}"#).expect("parse old config");
        assert_eq!(old.game_window, GameWindowConfig::default());
        assert_eq!(old.user_profile, UserProfileConfig::default());

        // Legacy `game_window` JSON without `input_mapping` defaults cleanly.
        let legacy_gw: NyxiaConfig =
            serde_json::from_str(r#"{"version":1,"game_window":{"width":1280.0}}"#)
                .expect("parse legacy game_window");
        assert_eq!(
            legacy_gw.game_window.input_mapping,
            InputMapping::standard_gamepad()
        );
    }

    #[test]
    fn game_window_normalize_clears_input_mapping_conflicts_with_release_shortcut() {
        let raw = r#"{
            "game_window": {
                "mouse_release_shortcut": "F10",
                "input_mapping": {
                    "preset": "StandardGamepad",
                    "a": "Space",
                    "b": "Space",
                    "x": "F3",
                    "y": "F10"
                }
            }
        }"#;
        let mut cfg: NyxiaConfig = serde_json::from_str(raw).expect("parse conflict config");
        cfg.normalize();
        let m = &cfg.game_window.input_mapping;
        assert_eq!(m.a, Some(crate::input_mapping::BindableKey::Space));
        assert_eq!(m.b, None);
        assert_eq!(m.x, None);
        assert_eq!(m.y, None);
        assert_eq!(m.preset, crate::input_mapping::InputPreset::Custom);
    }

    #[test]
    fn user_profile_config_normalizes_blank_long_and_zero_xuid() {
        let mut blank: NyxiaConfig =
            serde_json::from_str(r#"{"user_profile":{"gamertag":"   ","xuid":0}}"#)
                .expect("parse blank profile");
        blank.normalize();
        assert_eq!(
            blank.user_profile.gamertag,
            nyxia_hle::DEFAULT_USER_GAMERTAG
        );
        assert_eq!(blank.user_profile.xuid, nyxia_hle::DEFAULT_USER_XUID);

        let long_utf8 = format!(
            r#"{{"user_profile":{{"gamertag":"{}","xuid":123}}}}"#,
            "é".repeat(20)
        );
        let mut long: NyxiaConfig = serde_json::from_str(&long_utf8).expect("parse long profile");
        long.normalize();
        assert!(long.user_profile.gamertag.len() <= nyxia_hle::MAX_USER_GAMERTAG_BYTES);
        assert_eq!(long.user_profile.gamertag.len() % 2, 0);
        assert_eq!(long.user_profile.xuid, 123);
    }

    #[test]
    fn game_save_config_defaults_and_legacy_json_loading() {
        let def = GameSaveConfig::default();
        assert!(def.enabled);
        assert_eq!(def.custom_root, None);
        assert_eq!(def.slots, vec![SaveSlotEntry::default_slot()]);
        assert_eq!(def.active_slot_id, DEFAULT_SAVE_SLOT_ID);

        // Legacy config JSON without `game_saves` defaults cleanly.
        let legacy: NyxiaConfig =
            serde_json::from_str(r#"{"version":1}"#).expect("parse legacy config");
        assert_eq!(legacy.game_saves, GameSaveConfig::default());
    }

    #[test]
    fn game_save_config_normalizes_invalid_slots_empty_list_and_unknown_active_slot() {
        // Empty slots + unknown active slot + blank custom_root -> re-seeded with default.
        let mut empty: NyxiaConfig = serde_json::from_str(
            r#"{"game_saves":{"enabled":true,"custom_root":"   ","slots":[],"active_slot_id":"ghost"}}"#,
        )
        .expect("parse empty slots");
        empty.normalize();
        assert_eq!(empty.game_saves.custom_root, None);
        assert_eq!(empty.game_saves.slots, vec![SaveSlotEntry::default_slot()]);
        assert_eq!(empty.game_saves.active_slot_id, DEFAULT_SAVE_SLOT_ID);

        // Invalid IDs (uppercase, traversal, overlength, reserved device names, duplicates) filtered out.
        let overlong = "a".repeat(MAX_SAVE_SLOT_ID_LEN + 1);
        let raw = format!(
            r#"{{
                "game_saves": {{
                    "enabled": true,
                    "custom_root": "  ./my-saves  ",
                    "slots": [
                        {{"id": "../bad", "label": "Traversal"}},
                        {{"id": "UPPER", "label": "Upper"}},
                        {{"id": "con", "label": "Reserved"}},
                        {{"id": "{overlong}", "label": "Too Long"}},
                        {{"id": "slot_1", "label": "  First Run\n "}},
                        {{"id": "slot_1", "label": "Duplicate Ignored"}},
                        {{"id": "slot-2", "label": "   "}}
                    ],
                    "active_slot_id": "missing_slot"
                }}
            }}"#
        );
        let mut cfg: NyxiaConfig = serde_json::from_str(&raw).expect("parse mixed slots");
        cfg.normalize();
        assert_eq!(
            cfg.game_saves.custom_root,
            Some(PathBuf::from("./my-saves"))
        );
        assert_eq!(
            cfg.game_saves.slots,
            vec![
                SaveSlotEntry {
                    id: "slot_1".to_string(),
                    label: "First Run".to_string(),
                },
                SaveSlotEntry {
                    id: "slot-2".to_string(),
                    label: "slot-2".to_string(),
                },
            ]
        );
        // Unknown active slot falls back to first valid slot when "default" is absent.
        assert_eq!(cfg.game_saves.active_slot_id, "slot_1");

        // When "default" is present and active_slot_id is unknown, falls back to "default".
        let mut with_default: NyxiaConfig = serde_json::from_str(
            r#"{"game_saves":{"slots":[{"id":"alpha","label":"Alpha"},{"id":"default","label":"Default"}],"active_slot_id":"nope"}}"#,
        )
        .expect("parse with default");
        with_default.normalize();
        assert_eq!(with_default.game_saves.active_slot_id, DEFAULT_SAVE_SLOT_ID);
    }

    #[test]
    fn discord_presence_mode_defaults_to_show_title_and_round_trips() {
        let missing: NyxiaConfig = serde_json::from_str("{}").expect("parse empty config");
        assert_eq!(missing.discord_presence, DiscordPresenceMode::ShowTitle);

        for mode in DiscordPresenceMode::ALL {
            let cfg = NyxiaConfig {
                discord_presence: mode,
                ..NyxiaConfig::default()
            };
            let json = serde_json::to_string(&cfg).expect("serialize config");
            let parsed: NyxiaConfig = serde_json::from_str(&json).expect("deserialize config");
            assert_eq!(parsed.discord_presence, mode);
        }
    }

    #[test]
    fn console_model_defaults_to_series_s_and_round_trips_save_load() {
        assert_eq!(ConsoleModelSetting::default(), ConsoleModelSetting::SeriesS);
        assert_eq!(
            ConsoleModelSetting::ALL,
            [ConsoleModelSetting::SeriesS, ConsoleModelSetting::SeriesX]
        );
        assert_eq!(
            NyxiaConfig::default().console_model,
            ConsoleModelSetting::SeriesS
        );
        assert_eq!(
            NyxiaConfig::default().console_model.to_hle(),
            nyxia_hle::console_model::ConsoleModel::SeriesS
        );
        let (missing, missing_warnings) =
            parse_config_json_with_warnings(r#"{"version":1}"#).expect("parse legacy config");
        assert_eq!(missing.console_model, ConsoleModelSetting::SeriesS);
        assert!(
            missing_warnings.is_empty(),
            "missing console_model key must not warn: {missing_warnings:?}"
        );

        for model in ConsoleModelSetting::ALL {
            let path = temp_config_path(&format!("console-model-{model:?}"));
            let cfg = NyxiaConfig {
                console_model: model,
                ..NyxiaConfig::default()
            };
            save_config(&path, &cfg).expect("save config");
            let (loaded, status, warnings) = load_config_with_warnings(&path);
            assert_eq!(status, ConfigStorageStatus::PortableLoaded(path.clone()));
            assert_eq!(loaded.console_model, model);
            assert!(
                warnings.is_empty(),
                "valid console_model must not warn: {warnings:?}"
            );
            let _ = fs::remove_dir_all(path.parent().unwrap());
        }
    }

    #[test]
    fn console_model_unknown_value_falls_back_to_default_with_warning() {
        let path = temp_config_path("console-model-unknown");
        fs::write(
            &path,
            r#"{"console_model":"SeriesZ","selected_device":3,"default_chunk_kib":256}"#,
        )
        .expect("write config with unknown console_model");
        let (loaded, status, warnings) = load_config_with_warnings(&path);
        assert_eq!(status, ConfigStorageStatus::PortableLoaded(path.clone()));
        assert_eq!(loaded.console_model, ConsoleModelSetting::SeriesS);
        assert_eq!(loaded.selected_device, 3);
        assert_eq!(loaded.default_chunk_kib, 256);
        assert_eq!(warnings.len(), 1, "expected one warning, got {warnings:?}");
        assert!(
            warnings[0].contains("console_model"),
            "warning must name console_model: {}",
            warnings[0]
        );
        assert!(
            warnings[0].contains("Xbox Series S"),
            "warning must name Xbox Series S: {}",
            warnings[0]
        );
        let _ = fs::remove_dir_all(path.parent().unwrap());

        for bad_json in [
            r#"{"console_model":42,"selected_device":2}"#,
            r#"{"console_model":null,"selected_device":2}"#,
            r#"{"console_model":"","selected_device":2}"#,
        ] {
            let (cfg, parse_warnings) =
                parse_config_json_with_warnings(bad_json).expect("parse fallback config");
            assert_eq!(cfg.console_model, ConsoleModelSetting::SeriesS);
            assert_eq!(cfg.selected_device, 2);
            assert_eq!(parse_warnings.len(), 1, "expected warning for {bad_json}");
        }
    }
}
