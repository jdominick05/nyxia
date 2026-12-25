#![allow(dead_code)]
//! Effective save storage root resolution and named save slot path/CRUD helpers.
//!
//! Each save slot maps to an isolated directory layout under the resolved root:
//! - `<effective_root>/<slot_id>/gamesave` (`XGameSave` `NXGSAVE1` containers)
//! - `<effective_root>/<slot_id>/console` (writable console drives `settings:`, `p:`/`pls:`, `t:`)
//!
//! Renaming a slot mutates only its display label, never its immutable `id` or
//! on-disk directory path.

use std::fmt;
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use crate::config::{
    GameSaveConfig, MAX_SAVE_SLOT_ID_LEN, SaveSlotEntry, is_valid_save_slot_id,
    sanitize_save_slot_label,
};
use crate::save_storage::{console_storage_dir, gamesave_storage_dir};

/// Maximum number of save slots permitted in a single configuration.
pub const MAX_SAVE_SLOTS: usize = 128;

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

    /// Short human-readable label describing the provenance for Settings UI badges.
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
        /// Top-level save root containing `<slot_id>/` subdirectories.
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
    /// Slot directory (`<effective_root>/<slot_id>`).
    pub slot_dir: PathBuf,
    /// `XGameSave` container directory (`<effective_root>/<slot_id>/gamesave`).
    pub gamesave_dir: PathBuf,
    /// Writable console drives directory (`<effective_root>/<slot_id>/console`).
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
    /// Refused to delete the currently active save slot.
    CannotDeleteActiveSlot,
    /// Refused to delete the last remaining save slot.
    CannotDeleteLastSlot,
    /// Maximum configured slot count ([`MAX_SAVE_SLOTS`]) reached.
    SlotLimitReached,
    /// Refused to traverse a symlink or out-of-root directory while deleting slot data.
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
            Self::CannotDeleteActiveSlot => {
                write!(f, "cannot delete the currently active save slot")
            }
            Self::CannotDeleteLastSlot => write!(f, "cannot delete the last remaining save slot"),
            Self::SlotLimitReached => write!(f, "maximum number of save slots reached"),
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

/// Resolve the isolated host directories (`<effective_root>/<slot_id>/gamesave`
/// and `<effective_root>/<slot_id>/console`) for `slot_id`.
pub fn resolve_slot_paths(
    effective_root: &Path,
    slot_id: &str,
) -> Result<SaveSlotPaths, SaveSlotError> {
    if !is_valid_save_slot_id(slot_id) {
        return Err(SaveSlotError::InvalidSlotId);
    }
    let slot_dir = effective_root.join(slot_id);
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
    } else if let Some(first_valid) = config
        .slots
        .iter()
        .find(|s| is_valid_save_slot_id(&s.id))
        .map(|s| s.id.as_str())
    {
        first_valid
    } else {
        crate::config::DEFAULT_SAVE_SLOT_ID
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

/// Delete a non-active save slot from `config`.
///
/// Refuses to delete the currently active slot or the last remaining slot.
pub fn delete_save_slot(
    config: &mut GameSaveConfig,
    slot_id: &str,
) -> Result<SaveSlotEntry, SaveSlotError> {
    if !is_valid_save_slot_id(slot_id) {
        return Err(SaveSlotError::InvalidSlotId);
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

/// Safely delete a save slot's on-disk directory (`<effective_root>/<slot_id>`)
/// after canonicalized containment checks and symlink rejection.
///
/// Returns `Ok(true)` if the slot directory existed and was removed, or
/// `Ok(false)` if neither the root nor the slot directory existed.
pub fn delete_save_slot_data(effective_root: &Path, slot_id: &str) -> Result<bool, SaveSlotError> {
    if !is_valid_save_slot_id(slot_id) {
        return Err(SaveSlotError::InvalidSlotId);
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

    let slot_dir = canonical_root.join(slot_id);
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
    if !canonical_slot.starts_with(&canonical_root) || canonical_slot == canonical_root {
        return Err(SaveSlotError::PathUnsafe);
    }

    verify_subtree_no_symlinks(&canonical_slot)?;
    fs::remove_dir_all(&canonical_slot).map_err(|err| SaveSlotError::Io {
        op: "remove_slot_dir",
        kind: err.kind(),
    })?;
    Ok(true)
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
    if is_valid_save_slot_id(&base) && !config.slots.iter().any(|s| s.id == base) {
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
        if is_valid_save_slot_id(&candidate) && !config.slots.iter().any(|s| s.id == candidate) {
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
    fn slot_directory_mapping_matches_gamesave_and_console_layout() {
        let root = Path::new("saves-root");
        let paths = resolve_slot_paths(root, "slot-1").expect("valid slot paths");
        assert_eq!(paths.slot_id, "slot-1");
        assert_eq!(paths.slot_dir, root.join("slot-1"));
        assert_eq!(paths.gamesave_dir, root.join("slot-1").join("gamesave"));
        assert_eq!(paths.console_dir, root.join("slot-1").join("console"));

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
    fn slot_crud_create_rename_preserves_id_and_paths_and_protects_active_slot() {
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

        // Cannot delete active slot; can delete non-active slots.
        assert_eq!(
            delete_save_slot(&mut cfg, &s1.id),
            Err(SaveSlotError::CannotDeleteActiveSlot)
        );
        let deleted = delete_save_slot(&mut cfg, &s2.id).expect("delete s2");
        assert_eq!(deleted.id, s2.id);
        assert_eq!(
            delete_save_slot(&mut cfg, &s2.id),
            Err(SaveSlotError::SlotNotFound)
        );

        // Deleting remaining non-active slots leaves 1 slot, which cannot be deleted.
        let _ = delete_save_slot(&mut cfg, &s3.id).expect("delete s3");
        let _ = delete_save_slot(&mut cfg, "default").expect("delete default");
        assert_eq!(cfg.slots.len(), 1);
        assert_eq!(
            delete_save_slot(&mut cfg, &s1.id),
            Err(SaveSlotError::CannotDeleteLastSlot)
        );
    }

    #[test]
    fn delete_save_slot_data_removes_only_target_slot_directory() {
        let temp = TempRoot::new("delete-data");
        let slot_a = resolve_slot_paths(temp.path(), "default").unwrap();
        let slot_b = resolve_slot_paths(temp.path(), "slot-2").unwrap();
        fs::create_dir_all(&slot_a.gamesave_dir).unwrap();
        fs::create_dir_all(&slot_a.console_dir).unwrap();
        fs::create_dir_all(&slot_b.gamesave_dir).unwrap();
        fs::write(slot_a.console_dir.join("settings.dat"), b"keep").unwrap();
        fs::write(slot_b.gamesave_dir.join("dummy.gs"), b"remove").unwrap();

        assert_eq!(delete_save_slot_data(temp.path(), "slot-2"), Ok(true));
        assert!(!slot_b.slot_dir.exists());
        assert!(slot_a.console_dir.join("settings.dat").exists());

        // Missing slot returns Ok(false).
        assert_eq!(delete_save_slot_data(temp.path(), "slot-2"), Ok(false));
        // Invalid slot ID fails closed.
        assert_eq!(
            delete_save_slot_data(temp.path(), "../escape"),
            Err(SaveSlotError::InvalidSlotId)
        );
    }
}
