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
    /// Active temporal upscaling backend.
    #[serde(default)]
    pub upscaler_backend: UpscalerBackend,
    /// Active temporal upscaling quality preset.
    #[serde(default)]
    pub upscaler_quality: UpscalerQuality,
    /// Contrast-preserving sharpness (`0.0..=1.0`).
    #[serde(default = "default_sharpness")]
    pub upscaler_sharpness: f32,
    /// Enable FSR 3.1.5 Frame Generation when available.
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

/// Load `nyxia-config.json` from `path`, returning normalized defaults if absent
/// or unreadable.
#[must_use]
pub fn load_config(path: &Path) -> (NyxiaConfig, ConfigStorageStatus) {
    if !path.exists() {
        return (
            NyxiaConfig::default(),
            ConfigStorageStatus::PortableNew(path.to_path_buf()),
        );
    }

    match fs::read_to_string(path) {
        Ok(raw) => match serde_json::from_str::<NyxiaConfig>(&raw) {
            Ok(mut cfg) => {
                cfg.normalize();
                (cfg, ConfigStorageStatus::PortableLoaded(path.to_path_buf()))
            }
            Err(err) => (
                NyxiaConfig::default(),
                ConfigStorageStatus::InMemoryFallback {
                    path: path.to_path_buf(),
                    reason: format!("invalid JSON: {err}"),
                },
            ),
        },
        Err(err) => (
            NyxiaConfig::default(),
            ConfigStorageStatus::InMemoryFallback {
                path: path.to_path_buf(),
                reason: format!("read failed: {err}"),
            },
        ),
    }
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
}
