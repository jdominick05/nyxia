//! Effective save storage root resolution and named save slot path/CRUD helpers.
//!
//! Layout preserving backwards compatibility with `#645` flat installs:
//! - Default slot (`"default"`): maps directly onto the flat root so existing
//!   `#645` saves remain intact on upgrade:
//!   - `<effective_root>/gamesave` (`XGameSave` `NXGSAVE1` containers)
//!   - `<effective_root>/console` (writable console drives `settings:`, `p:`/`pls:`, `t:`)
//! - Non-default custom slots (`slot_id != "default"`): isolated under `slots/` so
//!   even slot IDs like `"gamesave"` or `"console"` can never collide with the
//!   default slot:
//!   - `<effective_root>/slots/<slot_id>/gamesave`
//!   - `<effective_root>/slots/<slot_id>/console`
//!
//! Renaming a slot mutates only its display label, never its immutable `id` or
//! on-disk directory path.

use std::ffi::OsString;
use std::fmt;
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use crate::config::{
    DEFAULT_SAVE_SLOT_ID, GameSaveConfig, MAX_SAVE_SLOT_ID_LEN, SaveSlotEntry,
    is_valid_save_slot_id, sanitize_save_slot_label,
};
use crate::save_storage::{
    SAVE_DIR_ENV, console_storage_dir, gamesave_storage_dir, platform_default_save_dir,
};

/// Maximum number of save slots permitted in a single configuration.
pub const MAX_SAVE_SLOTS: usize = 128;

const CUSTOM_SLOTS_DIR_NAME: &str = "slots";

/// Provenance of the effective save storage root.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SaveRootSource {
    /// Explicitly specified via CLI `--save-dir <DIR>`.
    CliFlag,
    /// Explicitly specified via `NYXIA_SAVE_DIR`.
    EnvVar,
    /// Configured via `nyxia-config.json` (`game_saves.custom_root`).
    ConfigCustom,
    /// Platform default user data directory.
    PlatformDefault,
    /// Disabled via `nyxia-config.json` (`game_saves.enabled = false`).
    DisabledByConfig,
    /// Disabled via `NYXIA_SAVE_DIR` (`""`, `"off"`, `"0"`, or `"none"`).
    DisabledByEnv,
}

impl SaveRootSource {
    /// Returns `true` when CLI or environment variables override the user's config.
    ///
    /// The Settings UI uses this to lock root editing when an external override wins.
    #[must_use]
    pub const fn is_external_override(self) -> bool {
        matches!(self, Self::CliFlag | Self::EnvVar | Self::DisabledByEnv)
    }

    /// Compact provenance pill label for the Settings and Save Manager UI.
    #[must_use]
    pub const fn badge_label(self) -> &'static str {
        match self {
            Self::CliFlag => "CLI",
            Self::EnvVar => "Environment",
            Self::ConfigCustom => "Custom",
            Self::PlatformDefault => "Default",
            Self::DisabledByConfig | Self::DisabledByEnv => "Ephemeral",
        }
    }

    /// Short human-readable label describing the provenance for Settings UI tooltips and captions.
    #[must_use]
    pub const fn display_label(self) -> &'static str {
        match self {
            Self::CliFlag => "CLI override (--save-dir)",
            Self::EnvVar => "Environment override (NYXIA_SAVE_DIR)",
            Self::ConfigCustom => "Custom folder",
            Self::PlatformDefault => "Default platform folder",
            Self::DisabledByConfig => "Disabled in Settings (ephemeral)",
            Self::DisabledByEnv => "Disabled by NYXIA_SAVE_DIR (ephemeral)",
        }
    }
}

/// Effective save storage location resolved before applying the active save slot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EffectiveSaveLocation {
    /// Disk-backed persistence rooted at `root`.
    Persistent {
        /// Top-level save root backing the flat `"default"` slot and `slots/<slot_id>/`.
        root: PathBuf,
        /// Provenance explaining how `root` was chosen.
        source: SaveRootSource,
    },
    /// Strictly in-memory ephemeral storage (no host disk writes).
    Ephemeral {
        /// Provenance explaining why persistence resolved to ephemeral.
        source: SaveRootSource,
    },
}

impl EffectiveSaveLocation {
    /// Returns the effective host save root when persistent, or `None` when ephemeral.
    #[must_use]
    pub fn root(&self) -> Option<&Path> {
        match self {
            Self::Persistent { root, .. } => Some(root.as_path()),
            Self::Ephemeral { .. } => None,
        }
    }

    /// Returns the [`SaveRootSource`] that produced this resolution.
    #[must_use]
    pub const fn source(&self) -> SaveRootSource {
        match self {
            Self::Persistent { source, .. } | Self::Ephemeral { source } => *source,
        }
    }

    /// Returns `true` when disk persistence is active.
    #[must_use]
    pub const fn is_persistent(&self) -> bool {
        matches!(self, Self::Persistent { .. })
    }

    /// Returns `true` when CLI `--save-dir` or `NYXIA_SAVE_DIR` overrides config.
    #[must_use]
    pub const fn is_overridden_by_cli_or_env(&self) -> bool {
        self.source().is_external_override()
    }
}

/// Resolved host directories for a single save slot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SaveSlotPaths {
    /// Immutable slot identifier (`[a-z0-9_-]{1,32}`).
    pub slot_id: String,
    /// Slot root directory (`<effective_root>` for `"default"`, or `<effective_root>/slots/<slot_id>`).
    pub slot_dir: PathBuf,
    /// `XGameSave` container directory (`<slot_dir>/gamesave`).
    pub gamesave_dir: PathBuf,
    /// Writable console drives directory (`<slot_dir>/console`).
    pub console_dir: PathBuf,
}

/// Privacy-safe errors returned by save slot resolution and CRUD helpers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SaveSlotError {
    /// Slot ID violates `[a-z0-9_-]{1,32}` or is a reserved device name.
    InvalidSlotId,
    /// Slot label was empty after trimming and control-character removal.
    EmptySlotLabel,
    /// No slot with the specified ID exists in the configuration.
    SlotNotFound,
    /// Refused to delete the built-in `"default"` slot.
    CannotDeleteDefaultSlot,
    /// Refused to delete the currently active save slot.
    CannotDeleteActiveSlot,
    /// Refused to delete the last remaining save slot.
    CannotDeleteLastSlot,
    /// Maximum configured slot count ([`MAX_SAVE_SLOTS`]) reached.
    SlotLimitReached,
    /// Source and destination slot IDs were identical or destination was already occupied.
    DestinationOccupied,
    /// Refused to traverse a symlink or out-of-root directory while touching slot data.
    PathUnsafe,
    /// Underlying filesystem error (reported by static op label and [`ErrorKind`] only).
    Io { op: &'static str, kind: ErrorKind },
}

impl fmt::Display for SaveSlotError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSlotId => write!(f, "invalid save slot identifier"),
            Self::EmptySlotLabel => write!(f, "save slot label must not be empty"),
            Self::SlotNotFound => write!(f, "save slot not found"),
            Self::CannotDeleteDefaultSlot => write!(f, "cannot delete the default save slot"),
            Self::CannotDeleteActiveSlot => {
                write!(f, "cannot delete the currently active save slot")
            }
            Self::CannotDeleteLastSlot => write!(f, "cannot delete the last remaining save slot"),
            Self::SlotLimitReached => write!(f, "maximum number of save slots reached"),
            Self::DestinationOccupied => {
                write!(f, "destination save slot already exists or matches source")
            }
            Self::PathUnsafe => write!(f, "refused unsafe or out-of-root save slot path"),
            Self::Io { op, kind } => write!(f, "save slot {op} failed ({kind:?})"),
        }
    }
}

impl std::error::Error for SaveSlotError {}

/// Resolve the effective save root using Pullfrog's precedence contract:
///
/// 1. `--save-dir` (`CliFlag`)
/// 2. `NYXIA_SAVE_DIR` (`EnvVar`, or `DisabledByEnv` for `""` / `"off"` / `"0"` / `"none"` case-insensitive)
/// 3. `!config.enabled` -> `Ephemeral { source: DisabledByConfig }`
/// 4. `config.custom_root` (`ConfigCustom`)
/// 5. `platform_default` (`PlatformDefault`)
#[must_use]
pub fn resolve_effective_save_root(
    cli_save_dir: Option<&Path>,
    env_save_dir: Option<&str>,
    config: &GameSaveConfig,
    platform_default: &Path,
) -> EffectiveSaveLocation {
    if let Some(cli_path) = cli_save_dir
        && !cli_path.as_os_str().is_empty()
    {
        return EffectiveSaveLocation::Persistent {
            root: cli_path.to_path_buf(),
            source: SaveRootSource::CliFlag,
        };
    }

    if let Some(raw_env) = env_save_dir {
        let trimmed = raw_env.trim();
        if trimmed.is_empty()
            || matches!(trimmed.to_ascii_lowercase().as_str(), "off" | "0" | "none")
        {
            return EffectiveSaveLocation::Ephemeral {
                source: SaveRootSource::DisabledByEnv,
            };
        }
        return EffectiveSaveLocation::Persistent {
            root: PathBuf::from(trimmed),
            source: SaveRootSource::EnvVar,
        };
    }

    if !config.enabled {
        return EffectiveSaveLocation::Ephemeral {
            source: SaveRootSource::DisabledByConfig,
        };
    }

    if let Some(custom) = &config.custom_root
        && !custom.as_os_str().is_empty()
    {
        if let Some(text) = custom.to_str() {
            let trimmed = text.trim();
            if !trimmed.is_empty() {
                return EffectiveSaveLocation::Persistent {
                    root: PathBuf::from(trimmed),
                    source: SaveRootSource::ConfigCustom,
                };
            }
        } else {
            return EffectiveSaveLocation::Persistent {
                root: custom.clone(),
                source: SaveRootSource::ConfigCustom,
            };
        }
    }

    if platform_default.as_os_str().is_empty() {
        return EffectiveSaveLocation::Ephemeral {
            source: SaveRootSource::PlatformDefault,
        };
    }

    EffectiveSaveLocation::Persistent {
        root: platform_default.to_path_buf(),
        source: SaveRootSource::PlatformDefault,
    }
}

/// Resolve the effective save root using live process environment (`NYXIA_SAVE_DIR`)
/// and platform user data directory defaults.
///
/// When `allow_config_and_platform` is `false` (used by headless `--boot-probe`),
/// persistence stays ephemeral unless explicitly opted in via CLI `--save-dir` or
/// `NYXIA_SAVE_DIR`.
#[must_use]
pub fn resolve_effective_save_root_for_process(
    cli_save_dir: Option<&Path>,
    config: &GameSaveConfig,
    allow_config_and_platform: bool,
) -> EffectiveSaveLocation {
    let env_os = std::env::var_os(SAVE_DIR_ENV);
    let platform = if allow_config_and_platform {
        platform_default_save_dir()
    } else {
        None
    };
    resolve_effective_save_root_from_env_os(
        cli_save_dir,
        env_os.as_deref(),
        config,
        platform.as_deref(),
        allow_config_and_platform,
    )
}

/// Pure testable resolver handling raw OS environment strings and opt-in probe mode.
#[must_use]
pub fn resolve_effective_save_root_from_env_os(
    cli_save_dir: Option<&Path>,
    env_save_dir: Option<&std::ffi::OsStr>,
    config: &GameSaveConfig,
    platform_default: Option<&Path>,
    allow_config_and_platform: bool,
) -> EffectiveSaveLocation {
    if let Some(cli_path) = cli_save_dir
        && !cli_path.as_os_str().is_empty()
    {
        return EffectiveSaveLocation::Persistent {
            root: cli_path.to_path_buf(),
            source: SaveRootSource::CliFlag,
        };
    }

    if let Some(raw_env) = env_save_dir {
        if let Some(text) = raw_env.to_str() {
            return resolve_effective_save_root(None, Some(text), config, Path::new(""));
        }
        return if raw_env.is_empty() {
            EffectiveSaveLocation::Ephemeral {
                source: SaveRootSource::DisabledByEnv,
            }
        } else {
            EffectiveSaveLocation::Persistent {
                root: PathBuf::from(OsString::from(raw_env)),
                source: SaveRootSource::EnvVar,
            }
        };
    }

    if !allow_config_and_platform {
        return EffectiveSaveLocation::Ephemeral {
            source: SaveRootSource::DisabledByConfig,
        };
    }

    resolve_effective_save_root(
        None,
        None,
        config,
        platform_default.unwrap_or_else(|| Path::new("")),
    )
}

/// Format a Unix epoch timestamp (seconds) as a compact UTC string
/// (`YYYY-MM-DD HH:MM:SS UTC`), or `"—"` when non-positive.
#[must_use]
pub fn format_unix_timestamp_utc(unix_secs: i64) -> String {
    if unix_secs <= 0 {
        return "—".to_string();
    }
    let days = unix_secs.div_euclid(86_400);
    let secs_of_day = unix_secs.rem_euclid(86_400);
    let hour = secs_of_day / 3_600;
    let minute = (secs_of_day % 3_600) / 60;
    let second = secs_of_day % 60;
    // Howard Hinnant's civil-from-days algorithm (Gregorian proleptic calendar).
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(m <= 2);
    format!("{year:04}-{m:02}-{d:02} {hour:02}:{minute:02}:{second:02} UTC")
}

/// Resolve the isolated host directories for `slot_id`:
///
/// - `"default"` maps directly onto `<effective_root>/gamesave` and
///   `<effective_root>/console` to preserve existing `#645` installs.
/// - Non-default custom slots map onto `<effective_root>/slots/<slot_id>/gamesave`
///   and `<effective_root>/slots/<slot_id>/console`.
pub fn resolve_slot_paths(
    effective_root: &Path,
    slot_id: &str,
) -> Result<SaveSlotPaths, SaveSlotError> {
    if !is_valid_save_slot_id(slot_id) {
        return Err(SaveSlotError::InvalidSlotId);
    }
    let slot_dir = if slot_id == DEFAULT_SAVE_SLOT_ID {
        effective_root.to_path_buf()
    } else {
        effective_root.join(CUSTOM_SLOTS_DIR_NAME).join(slot_id)
    };
    let gamesave_dir = gamesave_storage_dir(&slot_dir);
    let console_dir = console_storage_dir(&slot_dir);
    Ok(SaveSlotPaths {
        slot_id: slot_id.to_owned(),
        slot_dir,
        gamesave_dir,
        console_dir,
    })
}

/// Resolve the active save slot's host directories for a launch session.
///
/// Returns `Ok(None)` when `location` is [`EffectiveSaveLocation::Ephemeral`].
pub fn resolve_active_slot_paths(
    location: &EffectiveSaveLocation,
    config: &GameSaveConfig,
) -> Result<Option<SaveSlotPaths>, SaveSlotError> {
    let Some(root) = location.root() else {
        return Ok(None);
    };
    let active_id = if config.slots.iter().any(|s| s.id == config.active_slot_id)
        && is_valid_save_slot_id(&config.active_slot_id)
    {
        config.active_slot_id.as_str()
    } else if config.slots.iter().any(|s| s.id == DEFAULT_SAVE_SLOT_ID) {
        DEFAULT_SAVE_SLOT_ID
    } else if let Some(first_valid) = config
        .slots
        .iter()
        .find(|s| is_valid_save_slot_id(&s.id))
        .map(|s| s.id.as_str())
    {
        first_valid
    } else {
        DEFAULT_SAVE_SLOT_ID
    };
    resolve_slot_paths(root, active_id).map(Some)
}

/// Create a new save slot with a unique sanitized lowercase ID derived from `label`.
pub fn create_save_slot(
    config: &mut GameSaveConfig,
    label: &str,
) -> Result<SaveSlotEntry, SaveSlotError> {
    config.normalize();
    if config.slots.len() >= MAX_SAVE_SLOTS {
        return Err(SaveSlotError::SlotLimitReached);
    }
    let clean_label = sanitize_save_slot_label(label);
    if clean_label.is_empty() {
        return Err(SaveSlotError::EmptySlotLabel);
    }
    let id = generate_unique_slot_id(config, &clean_label)?;
    let entry = SaveSlotEntry {
        id,
        label: clean_label,
    };
    config.slots.push(entry.clone());
    Ok(entry)
}

/// Rename an existing save slot's display label without mutating its immutable
/// `id` or on-disk directory path.
pub fn rename_save_slot(
    config: &mut GameSaveConfig,
    slot_id: &str,
    new_label: &str,
) -> Result<SaveSlotEntry, SaveSlotError> {
    if !is_valid_save_slot_id(slot_id) {
        return Err(SaveSlotError::InvalidSlotId);
    }
    let clean_label = sanitize_save_slot_label(new_label);
    if clean_label.is_empty() {
        return Err(SaveSlotError::EmptySlotLabel);
    }
    let Some(slot) = config.slots.iter_mut().find(|s| s.id == slot_id) else {
        return Err(SaveSlotError::SlotNotFound);
    };
    slot.label = clean_label;
    Ok(slot.clone())
}

/// Switch the active save slot to an existing `slot_id`.
pub fn select_active_save_slot(
    config: &mut GameSaveConfig,
    slot_id: &str,
) -> Result<(), SaveSlotError> {
    if !is_valid_save_slot_id(slot_id) {
        return Err(SaveSlotError::InvalidSlotId);
    }
    if !config.slots.iter().any(|s| s.id == slot_id) {
        return Err(SaveSlotError::SlotNotFound);
    }
    config.active_slot_id = slot_id.to_owned();
    Ok(())
}

/// Duplicate an existing save slot into a newly created custom slot.
///
/// When `effective_root` is `Some(root)`, copies ONLY the source slot's
/// `gamesave/` and `console/` subdirectories into the new slot under
/// `<root>/slots/<new_id>/` (never recursing into `<root>/slots/` when
/// duplicating `"default"`). Rolls back the config entry if the copy fails.
pub fn duplicate_save_slot(
    config: &mut GameSaveConfig,
    effective_root: Option<&Path>,
    src_slot_id: &str,
    new_label: &str,
) -> Result<SaveSlotEntry, SaveSlotError> {
    if !is_valid_save_slot_id(src_slot_id) {
        return Err(SaveSlotError::InvalidSlotId);
    }
    if !config.slots.iter().any(|s| s.id == src_slot_id) {
        return Err(SaveSlotError::SlotNotFound);
    }
    let entry = create_save_slot(config, new_label)?;
    if let Some(root) = effective_root
        && let Err(err) = duplicate_save_slot_data(root, src_slot_id, &entry.id)
    {
        config.slots.retain(|s| s.id != entry.id);
        return Err(err);
    }
    Ok(entry)
}

/// Copy ONLY `gamesave/` and `console/` subdirectories from `src_slot_id` into
/// a fresh custom slot `dst_slot_id` under `<effective_root>/slots/<dst_slot_id>/`.
///
/// Refuses symlinks, refuses overwriting an existing non-empty destination slot,
/// and never recurses into `<effective_root>/slots/` when duplicating `"default"`.
pub fn duplicate_save_slot_data(
    effective_root: &Path,
    src_slot_id: &str,
    dst_slot_id: &str,
) -> Result<SaveSlotPaths, SaveSlotError> {
    if !is_valid_save_slot_id(src_slot_id) || !is_valid_save_slot_id(dst_slot_id) {
        return Err(SaveSlotError::InvalidSlotId);
    }
    if src_slot_id == dst_slot_id || dst_slot_id == DEFAULT_SAVE_SLOT_ID {
        return Err(SaveSlotError::DestinationOccupied);
    }
    let src_paths = resolve_slot_paths(effective_root, src_slot_id)?;
    let dst_paths = resolve_slot_paths(effective_root, dst_slot_id)?;

    match fs::symlink_metadata(&dst_paths.slot_dir) {
        Ok(_) => return Err(SaveSlotError::DestinationOccupied),
        Err(err) if err.kind() == ErrorKind::NotFound => {}
        Err(err) => {
            return Err(SaveSlotError::Io {
                op: "stat_dst_slot",
                kind: err.kind(),
            });
        }
    }

    let copy_result = (|| -> Result<(), SaveSlotError> {
        let mut created_dst = false;
        for (src_sub, dst_sub) in [
            (&src_paths.gamesave_dir, &dst_paths.gamesave_dir),
            (&src_paths.console_dir, &dst_paths.console_dir),
        ] {
            match fs::symlink_metadata(src_sub) {
                Ok(meta) => {
                    if meta.file_type().is_symlink() || !meta.is_dir() {
                        return Err(SaveSlotError::PathUnsafe);
                    }
                    if !created_dst {
                        fs::create_dir_all(&dst_paths.slot_dir).map_err(|err| {
                            SaveSlotError::Io {
                                op: "create_dst_slot",
                                kind: err.kind(),
                            }
                        })?;
                        created_dst = true;
                    }
                    copy_dir_no_symlinks(src_sub, dst_sub)?;
                }
                Err(err) if err.kind() == ErrorKind::NotFound => {}
                Err(err) => {
                    return Err(SaveSlotError::Io {
                        op: "stat_src_subdir",
                        kind: err.kind(),
                    });
                }
            }
        }
        Ok(())
    })();

    if let Err(err) = copy_result {
        let _ = fs::remove_dir_all(&dst_paths.slot_dir);
        return Err(err);
    }
    Ok(dst_paths)
}

/// Delete a non-active, non-default save slot from `config`.
///
/// Refuses to delete `"default"`, the currently active slot, or the last
/// remaining slot.
pub fn delete_save_slot(
    config: &mut GameSaveConfig,
    slot_id: &str,
) -> Result<SaveSlotEntry, SaveSlotError> {
    if !is_valid_save_slot_id(slot_id) {
        return Err(SaveSlotError::InvalidSlotId);
    }
    if slot_id == DEFAULT_SAVE_SLOT_ID {
        return Err(SaveSlotError::CannotDeleteDefaultSlot);
    }
    let Some(idx) = config.slots.iter().position(|s| s.id == slot_id) else {
        return Err(SaveSlotError::SlotNotFound);
    };
    if config.slots.len() <= 1 {
        return Err(SaveSlotError::CannotDeleteLastSlot);
    }
    if config.active_slot_id == slot_id {
        return Err(SaveSlotError::CannotDeleteActiveSlot);
    }
    Ok(config.slots.remove(idx))
}

/// Safely delete a non-default custom save slot's on-disk directory
/// (`<effective_root>/slots/<slot_id>`) after canonicalized containment checks
/// and symlink rejection.
///
/// Refuses `"default"` so the flat root and sibling `slots/` tree can never be
/// removed via slot deletion. Returns `Ok(true)` if the slot directory existed
/// and was removed, or `Ok(false)` if it did not exist.
pub fn delete_save_slot_data(effective_root: &Path, slot_id: &str) -> Result<bool, SaveSlotError> {
    if !is_valid_save_slot_id(slot_id) {
        return Err(SaveSlotError::InvalidSlotId);
    }
    if slot_id == DEFAULT_SAVE_SLOT_ID {
        return Err(SaveSlotError::CannotDeleteDefaultSlot);
    }
    let root_meta = match fs::metadata(effective_root) {
        Ok(m) => m,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(false),
        Err(err) => {
            return Err(SaveSlotError::Io {
                op: "stat_root",
                kind: err.kind(),
            });
        }
    };
    if !root_meta.is_dir() {
        return Err(SaveSlotError::PathUnsafe);
    }
    let canonical_root = fs::canonicalize(effective_root).map_err(|err| SaveSlotError::Io {
        op: "canonicalize_root",
        kind: err.kind(),
    })?;

    let slots_dir = canonical_root.join(CUSTOM_SLOTS_DIR_NAME);
    let slots_meta = match fs::symlink_metadata(&slots_dir) {
        Ok(m) => m,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(false),
        Err(err) => {
            return Err(SaveSlotError::Io {
                op: "stat_slots_dir",
                kind: err.kind(),
            });
        }
    };
    if slots_meta.file_type().is_symlink() || !slots_meta.is_dir() {
        return Err(SaveSlotError::PathUnsafe);
    }
    let canonical_slots = fs::canonicalize(&slots_dir).map_err(|err| SaveSlotError::Io {
        op: "canonicalize_slots_dir",
        kind: err.kind(),
    })?;
    if !canonical_slots.starts_with(&canonical_root) || canonical_slots == canonical_root {
        return Err(SaveSlotError::PathUnsafe);
    }

    let slot_dir = canonical_slots.join(slot_id);
    let slot_meta = match fs::symlink_metadata(&slot_dir) {
        Ok(m) => m,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(false),
        Err(err) => {
            return Err(SaveSlotError::Io {
                op: "stat_slot",
                kind: err.kind(),
            });
        }
    };
    if slot_meta.file_type().is_symlink() || !slot_meta.is_dir() {
        return Err(SaveSlotError::PathUnsafe);
    }
    let canonical_slot = fs::canonicalize(&slot_dir).map_err(|err| SaveSlotError::Io {
        op: "canonicalize_slot",
        kind: err.kind(),
    })?;
    if !canonical_slot.starts_with(&canonical_slots) || canonical_slot == canonical_slots {
        return Err(SaveSlotError::PathUnsafe);
    }

    verify_subtree_no_symlinks(&canonical_slot)?;
    fs::remove_dir_all(&canonical_slot).map_err(|err| SaveSlotError::Io {
        op: "remove_slot_dir",
        kind: err.kind(),
    })?;
    Ok(true)
}

fn copy_dir_no_symlinks(src: &Path, dst: &Path) -> Result<(), SaveSlotError> {
    fs::create_dir_all(dst).map_err(|err| SaveSlotError::Io {
        op: "create_copy_dir",
        kind: err.kind(),
    })?;
    let rd = fs::read_dir(src).map_err(|err| SaveSlotError::Io {
        op: "read_copy_src",
        kind: err.kind(),
    })?;
    for item in rd {
        let entry = item.map_err(|err| SaveSlotError::Io {
            op: "read_copy_entry",
            kind: err.kind(),
        })?;
        let ft = entry.file_type().map_err(|err| SaveSlotError::Io {
            op: "stat_copy_entry",
            kind: err.kind(),
        })?;
        if ft.is_symlink() {
            return Err(SaveSlotError::PathUnsafe);
        }
        let child_src = entry.path();
        let child_dst = dst.join(entry.file_name());
        if ft.is_dir() {
            copy_dir_no_symlinks(&child_src, &child_dst)?;
        } else if ft.is_file() {
            fs::copy(&child_src, &child_dst).map_err(|err| SaveSlotError::Io {
                op: "copy_slot_file",
                kind: err.kind(),
            })?;
        } else {
            return Err(SaveSlotError::PathUnsafe);
        }
    }
    Ok(())
}

fn verify_subtree_no_symlinks(dir: &Path) -> Result<(), SaveSlotError> {
    let mut stack = vec![dir.to_path_buf()];
    while let Some(current) = stack.pop() {
        let rd = fs::read_dir(&current).map_err(|err| SaveSlotError::Io {
            op: "read_slot_dir",
            kind: err.kind(),
        })?;
        for item in rd {
            let entry = item.map_err(|err| SaveSlotError::Io {
                op: "read_slot_entry",
                kind: err.kind(),
            })?;
            let ft = entry.file_type().map_err(|err| SaveSlotError::Io {
                op: "stat_slot_entry",
                kind: err.kind(),
            })?;
            if ft.is_symlink() {
                return Err(SaveSlotError::PathUnsafe);
            }
            if ft.is_dir() {
                stack.push(entry.path());
            }
        }
    }
    Ok(())
}

fn slugify_slot_label(label: &str) -> String {
    let mut out = String::new();
    let mut prev_sep = false;
    for ch in label.chars() {
        if out.len() >= MAX_SAVE_SLOT_ID_LEN {
            break;
        }
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_sep = false;
        } else if ch == '_' {
            if !out.is_empty() && !prev_sep {
                out.push('_');
                prev_sep = true;
            }
        } else if !out.is_empty() && !prev_sep {
            out.push('-');
            prev_sep = true;
        }
    }
    let trimmed = out.trim_matches(|c| c == '-' || c == '_');
    if trimmed.is_empty() {
        "slot".to_owned()
    } else if !is_valid_save_slot_id(trimmed) {
        let prefixed = format!("slot-{trimmed}");
        prefixed
            .chars()
            .take(MAX_SAVE_SLOT_ID_LEN)
            .collect::<String>()
    } else {
        trimmed.to_owned()
    }
}

fn generate_unique_slot_id(config: &GameSaveConfig, label: &str) -> Result<String, SaveSlotError> {
    let base = slugify_slot_label(label);
    if is_valid_save_slot_id(&base)
        && base != DEFAULT_SAVE_SLOT_ID
        && !config.slots.iter().any(|s| s.id == base)
    {
        return Ok(base);
    }
    for n in 2..=9999u32 {
        let suffix = format!("-{n}");
        let max_prefix = MAX_SAVE_SLOT_ID_LEN.saturating_sub(suffix.len());
        let prefix = base[..base.len().min(max_prefix)].trim_end_matches(|c| c == '-' || c == '_');
        let candidate = if prefix.is_empty() {
            format!("slot{suffix}")
        } else {
            format!("{prefix}{suffix}")
        };
        if is_valid_save_slot_id(&candidate)
            && candidate != DEFAULT_SAVE_SLOT_ID
            && !config.slots.iter().any(|s| s.id == candidate)
        {
            return Ok(candidate);
        }
    }
    Err(SaveSlotError::SlotLimitReached)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    struct TempRoot(PathBuf);

    impl TempRoot {
        fn new(tag: &str) -> Self {
            static SEQ: AtomicU64 = AtomicU64::new(1);
            let id = SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "nyxia-save-slots-test-{tag}-{}-{id}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).expect("create temp dir");
            Self(dir)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempRoot {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn precedence_matrix_cli_over_env_over_config_over_platform_default() {
        let platform = Path::new("platform-default-saves");
        let cfg_with_custom = GameSaveConfig {
            enabled: true,
            custom_root: Some(PathBuf::from("config-custom-saves")),
            ..GameSaveConfig::default()
        };

        // 1. --save-dir beats NYXIA_SAVE_DIR (even "off"), config, and platform default.
        let cli_wins = resolve_effective_save_root(
            Some(Path::new("cli-saves")),
            Some("off"),
            &GameSaveConfig {
                enabled: false,
                ..cfg_with_custom.clone()
            },
            platform,
        );
        assert_eq!(
            cli_wins,
            EffectiveSaveLocation::Persistent {
                root: PathBuf::from("cli-saves"),
                source: SaveRootSource::CliFlag,
            }
        );
        assert!(cli_wins.is_persistent());
        assert!(cli_wins.is_overridden_by_cli_or_env());

        // 2. NYXIA_SAVE_DIR beats config.enabled=false, config.custom_root, and platform default.
        let env_wins = resolve_effective_save_root(
            None,
            Some("  env-saves  "),
            &GameSaveConfig {
                enabled: false,
                ..cfg_with_custom.clone()
            },
            platform,
        );
        assert_eq!(
            env_wins,
            EffectiveSaveLocation::Persistent {
                root: PathBuf::from("env-saves"),
                source: SaveRootSource::EnvVar,
            }
        );
        assert!(env_wins.is_overridden_by_cli_or_env());

        // 3. config.custom_root beats platform default when enabled.
        let custom_wins = resolve_effective_save_root(None, None, &cfg_with_custom, platform);
        assert_eq!(
            custom_wins,
            EffectiveSaveLocation::Persistent {
                root: PathBuf::from("config-custom-saves"),
                source: SaveRootSource::ConfigCustom,
            }
        );
        assert!(!custom_wins.is_overridden_by_cli_or_env());

        // 4. Platform default wins when no CLI, env, or custom root is set.
        let default_wins =
            resolve_effective_save_root(None, None, &GameSaveConfig::default(), platform);
        assert_eq!(
            default_wins,
            EffectiveSaveLocation::Persistent {
                root: platform.to_path_buf(),
                source: SaveRootSource::PlatformDefault,
            }
        );
        assert!(!default_wins.is_overridden_by_cli_or_env());
    }

    #[test]
    fn env_disable_tokens_and_config_disabled_resolve_to_ephemeral() {
        let platform = Path::new("platform-default-saves");
        let enabled_cfg = GameSaveConfig {
            enabled: true,
            custom_root: Some(PathBuf::from("config-custom-saves")),
            ..GameSaveConfig::default()
        };

        for token in ["", "   ", "off", "OFF", "0", "none", "NoNe", " 0 "] {
            let loc = resolve_effective_save_root(None, Some(token), &enabled_cfg, platform);
            assert_eq!(
                loc,
                EffectiveSaveLocation::Ephemeral {
                    source: SaveRootSource::DisabledByEnv,
                },
                "token {token:?} must disable persistence"
            );
            assert!(!loc.is_persistent());
            assert!(loc.is_overridden_by_cli_or_env());
            assert_eq!(loc.root(), None);
        }

        let disabled_cfg = GameSaveConfig {
            enabled: false,
            custom_root: Some(PathBuf::from("config-custom-saves")),
            ..GameSaveConfig::default()
        };
        let loc = resolve_effective_save_root(None, None, &disabled_cfg, platform);
        assert_eq!(
            loc,
            EffectiveSaveLocation::Ephemeral {
                source: SaveRootSource::DisabledByConfig,
            }
        );
        assert!(!loc.is_persistent());
        assert!(!loc.is_overridden_by_cli_or_env());
        assert_eq!(
            resolve_active_slot_paths(&loc, &disabled_cfg).expect("ephemeral paths"),
            None
        );
    }

    #[test]
    fn slot_directory_mapping_preserves_flat_default_and_isolates_custom_slots() {
        let root = Path::new("saves-root");

        // Default slot maps directly onto legacy #645 flat layout.
        let def_paths = resolve_slot_paths(root, DEFAULT_SAVE_SLOT_ID).expect("default paths");
        assert_eq!(def_paths.slot_id, "default");
        assert_eq!(def_paths.slot_dir, root);
        assert_eq!(def_paths.gamesave_dir, root.join("gamesave"));
        assert_eq!(def_paths.console_dir, root.join("console"));

        // Custom slots live under <root>/slots/<slot_id>/ so even "gamesave" or "console"
        // cannot collide with the default slot's directories.
        for custom_id in ["slot-1", "gamesave", "console", "slots"] {
            let paths = resolve_slot_paths(root, custom_id).expect("custom slot paths");
            assert_eq!(paths.slot_id, custom_id);
            assert_eq!(paths.slot_dir, root.join("slots").join(custom_id));
            assert_eq!(
                paths.gamesave_dir,
                root.join("slots").join(custom_id).join("gamesave")
            );
            assert_eq!(
                paths.console_dir,
                root.join("slots").join(custom_id).join("console")
            );
            assert_ne!(paths.gamesave_dir, def_paths.gamesave_dir);
            assert_ne!(paths.console_dir, def_paths.console_dir);
        }

        // Reject traversal, uppercase, empty, overlength, and reserved device names.
        for bad in [
            "",
            "../escape",
            "a/b",
            "Slot1",
            "con",
            "nul",
            &"a".repeat(33),
        ] {
            assert_eq!(
                resolve_slot_paths(root, bad),
                Err(SaveSlotError::InvalidSlotId),
                "bad slot id {bad:?} must fail"
            );
        }
    }

    #[test]
    fn upgrade_from_legacy_flat_root_preserves_saves_and_duplicate_skips_slots_dir() {
        let temp = TempRoot::new("upgrade-flat");
        let root = temp.path();

        // Seed a legacy #645 flat install (<root>/gamesave + <root>/console) using a valid
        // loose import so real NXGSAVE1 container files exist on disk.
        let seed_export = temp.path().join("_seed_loose");
        fs::create_dir_all(seed_export.join("payloads")).unwrap();
        fs::write(
            seed_export.join("payloads").join("save.bin"),
            b"legacy-save",
        )
        .unwrap();
        fs::write(
            seed_export.join(nyxia_hle::LOOSE_EXPORT_MANIFEST_FILENAME),
            r#"{
                "schema_version": 1,
                "format": "nyxia-loose-gamesave",
                "partitions": [{
                    "scid": "00000000-0000-0000-0000-000000000645",
                    "xuid": "0x0009000000000001",
                    "containers": [{
                        "name": "main",
                        "display_name": "Legacy 645 Save",
                        "last_modified_unix_secs": 1700000000,
                        "blobs": [{
                            "name": "data",
                            "size_bytes": 11,
                            "file": "payloads/save.bin"
                        }]
                    }]
                }]
            }"#,
        )
        .unwrap();
        nyxia_hle::import_loose_saves(
            &seed_export,
            &root.join("gamesave"),
            nyxia_hle::ImportConflictPolicy::FailIfNonEmpty,
        )
        .expect("seed legacy flat gamesave");
        fs::remove_dir_all(&seed_export).unwrap();

        fs::create_dir_all(root.join("console")).unwrap();
        fs::write(
            root.join("console").join("settings.dat"),
            b"legacy-settings",
        )
        .unwrap();

        // Also place an unrelated custom slot under <root>/slots/other/.
        let other_dir = root.join("slots").join("other").join("console");
        fs::create_dir_all(&other_dir).unwrap();
        fs::write(other_dir.join("other.dat"), b"do-not-copy").unwrap();

        // Upgrading user opens default config: active slot resolves directly onto legacy flat dirs.
        let mut cfg = GameSaveConfig::default();
        let loc = resolve_effective_save_root(None, None, &cfg, root);
        let active = resolve_active_slot_paths(&loc, &cfg)
            .expect("resolve active")
            .expect("persistent");
        assert_eq!(active.slot_id, "default");
        assert_eq!(active.gamesave_dir, root.join("gamesave"));
        assert_eq!(active.console_dir, root.join("console"));

        let inv = nyxia_hle::browse_gamesave_root(&active.gamesave_dir).expect("browse legacy");
        assert_eq!(inv.total_containers(), 1);
        assert_eq!(
            inv.partitions[0].containers[0].display_name,
            "Legacy 645 Save"
        );
        assert_eq!(
            fs::read(active.console_dir.join("settings.dat")).unwrap(),
            b"legacy-settings"
        );

        // Duplicate "default" -> custom slot: copies ONLY gamesave/ and console/, NOT slots/!
        let dup = duplicate_save_slot(&mut cfg, Some(root), DEFAULT_SAVE_SLOT_ID, "Checkpoint 1")
            .expect("duplicate default slot");
        assert_eq!(dup.id, "checkpoint-1");
        let dup_paths = resolve_slot_paths(root, &dup.id).unwrap();
        assert_eq!(dup_paths.slot_dir, root.join("slots").join("checkpoint-1"));
        assert!(!dup_paths.slot_dir.join("slots").exists());

        let dup_inv =
            nyxia_hle::browse_gamesave_root(&dup_paths.gamesave_dir).expect("browse duplicated");
        assert_eq!(dup_inv, inv);
        assert_eq!(
            fs::read(dup_paths.console_dir.join("settings.dat")).unwrap(),
            b"legacy-settings"
        );
    }

    #[test]
    fn slot_crud_create_rename_preserves_id_and_paths_and_protects_default_and_active_slot() {
        let root = Path::new("saves-root");
        let mut cfg = GameSaveConfig::default();

        // Create two slots with colliding labels -> unique sanitized IDs.
        let s1 = create_save_slot(&mut cfg, "New Game+ Run!").expect("create s1");
        assert_eq!(s1.id, "new-game-run");
        assert_eq!(s1.label, "New Game+ Run!");

        let s2 = create_save_slot(&mut cfg, "New Game+ Run!").expect("create s2");
        assert_eq!(s2.id, "new-game-run-2");
        assert_eq!(s2.label, "New Game+ Run!");

        // Reserved device name label gets safe prefix.
        let s3 = create_save_slot(&mut cfg, "AUX").expect("create s3");
        assert!(is_valid_save_slot_id(&s3.id));
        assert_ne!(s3.id, "aux");

        // Paths before rename.
        let paths_before = resolve_slot_paths(root, &s1.id).expect("paths before");

        // Rename updates label ONLY; ID and directory paths stay immutable!
        let renamed = rename_save_slot(&mut cfg, &s1.id, "100% Completion").expect("rename slot");
        assert_eq!(renamed.id, s1.id);
        assert_eq!(renamed.label, "100% Completion");
        let paths_after = resolve_slot_paths(root, &renamed.id).expect("paths after");
        assert_eq!(paths_before, paths_after);

        // Blank labels are rejected.
        assert_eq!(
            rename_save_slot(&mut cfg, &s1.id, "   \n\t "),
            Err(SaveSlotError::EmptySlotLabel)
        );
        assert_eq!(
            create_save_slot(&mut cfg, "   "),
            Err(SaveSlotError::EmptySlotLabel)
        );

        // Switch active slot and verify active paths resolve to it.
        select_active_save_slot(&mut cfg, &s1.id).expect("select s1");
        assert_eq!(cfg.active_slot_id, s1.id);
        let loc = EffectiveSaveLocation::Persistent {
            root: root.to_path_buf(),
            source: SaveRootSource::PlatformDefault,
        };
        let active_paths = resolve_active_slot_paths(&loc, &cfg)
            .expect("resolve active")
            .expect("persistent");
        assert_eq!(active_paths, paths_before);

        // Cannot delete active slot or "default"; can delete non-active custom slots.
        assert_eq!(
            delete_save_slot(&mut cfg, &s1.id),
            Err(SaveSlotError::CannotDeleteActiveSlot)
        );
        assert_eq!(
            delete_save_slot(&mut cfg, DEFAULT_SAVE_SLOT_ID),
            Err(SaveSlotError::CannotDeleteDefaultSlot)
        );
        let deleted = delete_save_slot(&mut cfg, &s2.id).expect("delete s2");
        assert_eq!(deleted.id, s2.id);
        assert_eq!(
            delete_save_slot(&mut cfg, &s2.id),
            Err(SaveSlotError::SlotNotFound)
        );
        let _ = delete_save_slot(&mut cfg, &s3.id).expect("delete s3");
    }

    #[test]
    fn delete_save_slot_data_refuses_default_and_removes_only_target_custom_slot() {
        let temp = TempRoot::new("delete-data");
        let slot_def = resolve_slot_paths(temp.path(), DEFAULT_SAVE_SLOT_ID).unwrap();
        let slot_b = resolve_slot_paths(temp.path(), "slot-2").unwrap();
        fs::create_dir_all(&slot_def.gamesave_dir).unwrap();
        fs::create_dir_all(&slot_def.console_dir).unwrap();
        fs::create_dir_all(&slot_b.gamesave_dir).unwrap();
        fs::write(slot_def.console_dir.join("settings.dat"), b"keep").unwrap();
        fs::write(slot_b.gamesave_dir.join("dummy.gs"), b"remove").unwrap();

        // Refuses to delete "default".
        assert_eq!(
            delete_save_slot_data(temp.path(), DEFAULT_SAVE_SLOT_ID),
            Err(SaveSlotError::CannotDeleteDefaultSlot)
        );
        assert!(slot_def.console_dir.join("settings.dat").exists());

        // Removes only <root>/slots/slot-2, leaving flat default intact.
        assert_eq!(delete_save_slot_data(temp.path(), "slot-2"), Ok(true));
        assert!(!slot_b.slot_dir.exists());
        assert!(slot_def.console_dir.join("settings.dat").exists());

        // Missing slot returns Ok(false).
        assert_eq!(delete_save_slot_data(temp.path(), "slot-2"), Ok(false));
        // Invalid slot ID fails closed.
        assert_eq!(
            delete_save_slot_data(temp.path(), "../escape"),
            Err(SaveSlotError::InvalidSlotId)
        );
    }

    #[test]
    fn root_source_badge_labels_and_probe_opt_in_precedence() {
        assert_eq!(SaveRootSource::CliFlag.badge_label(), "CLI");
        assert_eq!(SaveRootSource::EnvVar.badge_label(), "Environment");
        assert_eq!(SaveRootSource::ConfigCustom.badge_label(), "Custom");
        assert_eq!(SaveRootSource::PlatformDefault.badge_label(), "Default");
        assert_eq!(SaveRootSource::DisabledByConfig.badge_label(), "Ephemeral");
        assert_eq!(SaveRootSource::DisabledByEnv.badge_label(), "Ephemeral");

        let cfg = GameSaveConfig {
            enabled: true,
            custom_root: Some(PathBuf::from("custom-root")),
            ..GameSaveConfig::default()
        };
        let platform = Path::new("platform-default");

        // Boot-probe mode (`allow_config_and_platform = false`) stays ephemeral when
        // neither CLI `--save-dir` nor `NYXIA_SAVE_DIR` is supplied.
        let probe_default =
            resolve_effective_save_root_from_env_os(None, None, &cfg, Some(platform), false);
        assert_eq!(
            probe_default,
            EffectiveSaveLocation::Ephemeral {
                source: SaveRootSource::DisabledByConfig,
            }
        );

        // Boot-probe opts in via CLI `--save-dir` or `NYXIA_SAVE_DIR`, and respects `off`.
        let probe_cli = resolve_effective_save_root_from_env_os(
            Some(Path::new("probe-cli")),
            Some(std::ffi::OsStr::new("off")),
            &cfg,
            Some(platform),
            false,
        );
        assert_eq!(
            probe_cli,
            EffectiveSaveLocation::Persistent {
                root: PathBuf::from("probe-cli"),
                source: SaveRootSource::CliFlag,
            }
        );
        let probe_env = resolve_effective_save_root_from_env_os(
            None,
            Some(std::ffi::OsStr::new("probe-env")),
            &cfg,
            Some(platform),
            false,
        );
        assert_eq!(
            probe_env,
            EffectiveSaveLocation::Persistent {
                root: PathBuf::from("probe-env"),
                source: SaveRootSource::EnvVar,
            }
        );
        let probe_env_off = resolve_effective_save_root_from_env_os(
            None,
            Some(std::ffi::OsStr::new("none")),
            &cfg,
            Some(platform),
            false,
        );
        assert_eq!(
            probe_env_off,
            EffectiveSaveLocation::Ephemeral {
                source: SaveRootSource::DisabledByEnv,
            }
        );

        // Boot-probe resolves explicit `--save-dir` onto the deterministic flat default slot
        // (`<root>/{gamesave,console}`) using `GameSaveConfig::default()`.
        let probe_default_cfg = GameSaveConfig::default();
        let probe_paths = resolve_active_slot_paths(&probe_cli, &probe_default_cfg)
            .expect("resolve probe slot")
            .expect("persistent probe");
        assert_eq!(probe_paths.slot_id, DEFAULT_SAVE_SLOT_ID);
        assert_eq!(
            probe_paths.gamesave_dir,
            PathBuf::from("probe-cli/gamesave")
        );
        assert_eq!(probe_paths.console_dir, PathBuf::from("probe-cli/console"));
    }

    #[test]
    fn format_unix_timestamp_utc_formats_known_epochs() {
        assert_eq!(format_unix_timestamp_utc(0), "—");
        assert_eq!(format_unix_timestamp_utc(-10), "—");
        assert_eq!(format_unix_timestamp_utc(1), "1970-01-01 00:00:01 UTC");
        assert_eq!(
            format_unix_timestamp_utc(1_700_000_000),
            "2023-11-14 22:13:20 UTC"
        );
        // Leap day 2024-02-29 12:34:56 UTC
        assert_eq!(
            format_unix_timestamp_utc(1_709_210_096),
            "2024-02-29 12:34:56 UTC"
        );
    }
}
