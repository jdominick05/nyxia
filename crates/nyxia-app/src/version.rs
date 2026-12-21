//! Build-time version and Git commit metadata for `nyxia-app`.

use crate::updater::SemVer;

/// Release tag embedded at build time (e.g. `v0.1.0-alpha.1` or `dev-abc1234`).
pub const RELEASE_TAG: &str = env!("NYXIA_RELEASE_TAG");
/// Cargo package version embedded at build time (e.g. `0.1.0-alpha.1`).
pub const PKG_VERSION: &str = env!("CARGO_PKG_VERSION");
/// Short 7-character Git commit SHA embedded at build time, or `"unknown"`.
pub const GIT_SHA: &str = env!("NYXIA_GIT_SHA");
/// Short 7-character pinned Gantry Git commit SHA extracted from workspace `Cargo.toml`.
pub const GANTRY_GIT_SHA: &str = env!("NYXIA_GANTRY_SHA");
/// Static CLI `--version` string combining release tag and short Git SHA.
pub const CLI_VERSION: &str = concat!(env!("NYXIA_RELEASE_TAG"), " (", env!("NYXIA_GIT_SHA"), ")");

/// Human-facing display version (the release tag, e.g. `"v0.1.0-alpha.1"`).
#[must_use]
pub const fn display_version() -> &'static str {
    RELEASE_TAG
}

/// Version string used for SemVer update comparisons.
///
/// Uses [`RELEASE_TAG`] when it parses as valid SemVer; otherwise falls back to
/// [`PKG_VERSION`] so `dev-xxxxxxx` builds still compare cleanly against releases.
#[must_use]
pub fn comparison_version() -> &'static str {
    if SemVer::parse(RELEASE_TAG).is_some() {
        RELEASE_TAG
    } else {
        PKG_VERSION
    }
}

/// Full version string including short Git SHA when available.
#[must_use]
pub fn full_version_string() -> String {
    if GIT_SHA == "unknown" || GIT_SHA.is_empty() {
        display_version().to_string()
    } else {
        format!("{} ({GIT_SHA})", display_version())
    }
}

/// Main desktop window title including the installed display version.
#[must_use]
pub fn window_title() -> String {
    format!("Nyxia {} — Xbox Series X|S Emulator", display_version())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn version_constants_are_non_empty() {
        assert!(!RELEASE_TAG.is_empty());
        assert!(!PKG_VERSION.is_empty());
        assert!(!GIT_SHA.is_empty());
        assert!(!GANTRY_GIT_SHA.is_empty());
        assert!(
            GANTRY_GIT_SHA == "unknown"
                || (GANTRY_GIT_SHA.len() == 7
                    && GANTRY_GIT_SHA.bytes().all(|b| b.is_ascii_hexdigit())),
            "unexpected GANTRY_GIT_SHA: `{GANTRY_GIT_SHA}`"
        );
    }

    #[test]
    fn comparison_version_parses_as_semver() {
        assert!(
            SemVer::parse(comparison_version()).is_some(),
            "comparison_version() `{}` must parse as SemVer",
            comparison_version()
        );
    }

    #[test]
    fn full_version_and_window_title_include_display_version() {
        let full = full_version_string();
        assert!(full.starts_with(display_version()));
        if GIT_SHA != "unknown" {
            assert!(full.contains(GIT_SHA));
        }
        let title = window_title();
        assert!(title.contains(display_version()));
        assert!(title.starts_with("Nyxia "));
    }
}
