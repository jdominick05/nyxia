//! Save storage directory resolution for persistent console drives (`settings:`,
//! `p:`/`pls:`, `t:`) and `XGameSave` host persistence.
//!
//! Precedence:
//! 1. Explicit CLI `--save-dir <DIR>`
//! 2. `NYXIA_SAVE_DIR` environment override (`""`, whitespace, `"off"`, `"0"`,
//!    or `"none"` ASCII case-insensitive disables persistence / stays ephemeral)
//! 3. Platform user data directory when `use_platform_default` is `true`
//!    (Windows: `%LOCALAPPDATA%/nyxia/saves`, macOS: `$HOME/Library/Application Support/nyxia/saves`,
//!    other Unix: `$XDG_DATA_HOME/nyxia/saves` or `$HOME/.local/share/nyxia/saves`)
//! 4. Ephemeral (`None`) if unavailable or disabled.

use std::ffi::OsString;
use std::path::{Path, PathBuf};

/// Environment variable overriding the persistent save storage root.
pub(crate) const SAVE_DIR_ENV: &str = "NYXIA_SAVE_DIR";

const SAVE_SUBDIR: &str = "nyxia";
const SAVE_DIR_NAME: &str = "saves";
const CONSOLE_DIR_NAME: &str = "console";
const GAMESAVE_DIR_NAME: &str = "gamesave";

/// Subdirectory under a resolved save root backing writable console drives
/// (`settings:`, `p:`/`pls:`, `t:`).
pub(crate) fn console_storage_dir(save_dir: &Path) -> PathBuf {
    save_dir.join(CONSOLE_DIR_NAME)
}

/// Subdirectory under a resolved save root backing `XGameSave` container files.
pub(crate) fn gamesave_storage_dir(save_dir: &Path) -> PathBuf {
    save_dir.join(GAMESAVE_DIR_NAME)
}

/// Resolve the platform default user data directory for persistent saves
/// (`%LOCALAPPDATA%/nyxia/saves` on Windows,
/// `$HOME/Library/Application Support/nyxia/saves` on macOS,
/// `$XDG_DATA_HOME/nyxia/saves` or `$HOME/.local/share/nyxia/saves` on other Unix).
pub(crate) fn platform_default_save_dir() -> Option<PathBuf> {
    default_platform_save_dir(
        std::env::var_os("LOCALAPPDATA"),
        std::env::var_os("XDG_DATA_HOME"),
        std::env::var_os("HOME"),
    )
}

/// Pure testable resolver for save storage directory precedence.
#[cfg(test)]
pub(crate) fn resolve_save_dir_from_env(
    cli_override: Option<&Path>,
    env_override: Option<OsString>,
    use_platform_default: bool,
    local_app_data: Option<OsString>,
    xdg_data_home: Option<OsString>,
    home: Option<OsString>,
) -> Option<PathBuf> {
    if let Some(path) = cli_override {
        return Some(path.to_path_buf());
    }
    if let Some(raw) = env_override {
        return parse_save_dir_env_override(raw);
    }
    if use_platform_default {
        return default_platform_save_dir(local_app_data, xdg_data_home, home);
    }
    None
}

#[cfg(test)]
fn parse_save_dir_env_override(raw: OsString) -> Option<PathBuf> {
    if let Some(text) = raw.to_str() {
        let trimmed = text.trim();
        if trimmed.is_empty()
            || matches!(trimmed.to_ascii_lowercase().as_str(), "off" | "0" | "none")
        {
            return None;
        }
        return Some(PathBuf::from(trimmed));
    }
    if raw.is_empty() {
        None
    } else {
        Some(PathBuf::from(raw))
    }
}

#[cfg(target_os = "windows")]
fn default_platform_save_dir(
    local_app_data: Option<OsString>,
    _xdg_data_home: Option<OsString>,
    _home: Option<OsString>,
) -> Option<PathBuf> {
    let base = local_app_data.filter(|v| !v.is_empty())?;
    Some(PathBuf::from(base).join(SAVE_SUBDIR).join(SAVE_DIR_NAME))
}

#[cfg(target_os = "macos")]
fn default_platform_save_dir(
    _local_app_data: Option<OsString>,
    _xdg_data_home: Option<OsString>,
    home: Option<OsString>,
) -> Option<PathBuf> {
    let base = home.filter(|v| !v.is_empty())?;
    Some(
        PathBuf::from(base)
            .join("Library")
            .join("Application Support")
            .join(SAVE_SUBDIR)
            .join(SAVE_DIR_NAME),
    )
}

#[cfg(all(not(target_os = "windows"), not(target_os = "macos")))]
fn default_platform_save_dir(
    _local_app_data: Option<OsString>,
    xdg_data_home: Option<OsString>,
    home: Option<OsString>,
) -> Option<PathBuf> {
    if let Some(base) = xdg_data_home.filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(base).join(SAVE_SUBDIR).join(SAVE_DIR_NAME));
    }
    let base = home.filter(|v| !v.is_empty())?;
    Some(
        PathBuf::from(base)
            .join(".local")
            .join("share")
            .join(SAVE_SUBDIR)
            .join(SAVE_DIR_NAME),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_override_takes_precedence_over_env_and_default() {
        let cli_path = Path::new("custom-saves");
        let resolved = resolve_save_dir_from_env(
            Some(cli_path),
            Some(OsString::from("off")),
            true,
            Some(OsString::from("local-base")),
            Some(OsString::from("xdg-base")),
            Some(OsString::from("home-base")),
        );
        assert_eq!(resolved, Some(cli_path.to_path_buf()));
    }

    #[test]
    fn env_override_disables_persistence_for_off_tokens() {
        for token in ["", "   ", "off", "OFF", "0", "none", "NoNe", " 0 "] {
            let resolved = resolve_save_dir_from_env(
                None,
                Some(OsString::from(token)),
                true,
                Some(OsString::from("local-base")),
                Some(OsString::from("xdg-base")),
                Some(OsString::from("home-base")),
            );
            assert_eq!(resolved, None, "token {token:?} should disable saves");
        }
    }

    #[test]
    fn env_override_selects_trimmed_dir_even_when_platform_default_is_off() {
        let resolved = resolve_save_dir_from_env(
            None,
            Some(OsString::from("  custom-env-saves  ")),
            false,
            None,
            None,
            None,
        );
        assert_eq!(resolved, Some(PathBuf::from("custom-env-saves")));
    }

    #[test]
    fn platform_default_is_skipped_when_disabled_and_falls_back_to_none_when_missing() {
        let disabled = resolve_save_dir_from_env(
            None,
            None,
            false,
            Some(OsString::from("local-base")),
            Some(OsString::from("xdg-base")),
            Some(OsString::from("home-base")),
        );
        assert_eq!(disabled, None);

        let missing_env = resolve_save_dir_from_env(None, None, true, None, None, None);
        assert_eq!(missing_env, None);

        let empty_env = resolve_save_dir_from_env(
            None,
            None,
            true,
            Some(OsString::new()),
            Some(OsString::new()),
            Some(OsString::new()),
        );
        assert_eq!(empty_env, None);
    }

    #[cfg(target_os = "windows")]
    #[test]
    fn windows_platform_default_uses_local_app_data() {
        let resolved = resolve_save_dir_from_env(
            None,
            None,
            true,
            Some(OsString::from("sample-local")),
            Some(OsString::from("ignored-xdg")),
            Some(OsString::from("ignored-home")),
        );
        assert_eq!(
            resolved,
            Some(PathBuf::from("sample-local").join("nyxia").join("saves"))
        );
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn macos_platform_default_uses_application_support() {
        let resolved = resolve_save_dir_from_env(
            None,
            None,
            true,
            None,
            None,
            Some(OsString::from("/tmp/sample-home")),
        );
        assert_eq!(
            resolved,
            Some(PathBuf::from(
                "/tmp/sample-home/Library/Application Support/nyxia/saves"
            ))
        );
    }

    #[cfg(all(not(target_os = "windows"), not(target_os = "macos")))]
    #[test]
    fn unix_platform_default_prefers_xdg_data_home_then_home_local_share() {
        let from_xdg = resolve_save_dir_from_env(
            None,
            None,
            true,
            None,
            Some(OsString::from("/xdg/data")),
            Some(OsString::from("/tmp/sample-home")),
        );
        assert_eq!(from_xdg, Some(PathBuf::from("/xdg/data/nyxia/saves")));

        let from_home = resolve_save_dir_from_env(
            None,
            None,
            true,
            None,
            None,
            Some(OsString::from("/tmp/sample-home")),
        );
        assert_eq!(
            from_home,
            Some(PathBuf::from("/tmp/sample-home/.local/share/nyxia/saves"))
        );
    }

    #[test]
    fn storage_subdirectories_match_layout() {
        let root = Path::new("saves-root");
        assert_eq!(console_storage_dir(root), root.join("console"));
        assert_eq!(gamesave_storage_dir(root), root.join("gamesave"));
    }
}
