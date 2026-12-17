//! Pure-Rust SemVer 2.0.0 parser and GitHub Releases update checker.

use std::cmp::Ordering;
use std::fmt;
use std::time::Duration;

use serde::Deserialize;

use crate::ui::validate_https_url;
use crate::version;

/// GitHub Releases API endpoint for Nyxia.
pub const RELEASES_API_URL: &str =
    "https://api.github.com/repos/jdominick05/nyxia/releases?per_page=10";
/// Public GitHub Releases page URL for Nyxia.
pub const RELEASES_PAGE_URL: &str = "https://github.com/jdominick05/nyxia/releases";

const RELEASES_URL_PREFIX: &str = "https://github.com/jdominick05/nyxia/releases/";
const RELEASES_DOWNLOAD_PREFIX: &str = "https://github.com/jdominick05/nyxia/releases/download/";

/// A pre-release dot-separated identifier per SemVer 2.0.0.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PreReleaseId {
    Numeric(u64),
    AlphaNum(String),
}

impl Ord for PreReleaseId {
    fn cmp(&self, other: &Self) -> Ordering {
        match (self, other) {
            (Self::Numeric(a), Self::Numeric(b)) => a.cmp(b),
            (Self::Numeric(_), Self::AlphaNum(_)) => Ordering::Less,
            (Self::AlphaNum(_), Self::Numeric(_)) => Ordering::Greater,
            (Self::AlphaNum(a), Self::AlphaNum(b)) => a.cmp(b),
        }
    }
}

impl PartialOrd for PreReleaseId {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl fmt::Display for PreReleaseId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Numeric(n) => write!(f, "{n}"),
            Self::AlphaNum(s) => f.write_str(s),
        }
    }
}

/// Parsed Semantic Version (`major.minor.patch[-pre.release]`, ignoring `+build`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SemVer {
    pub major: u64,
    pub minor: u64,
    pub patch: u64,
    pub pre_release: Vec<PreReleaseId>,
}

impl SemVer {
    /// Parse a SemVer 2.0.0 string with an optional leading `v` or `V`.
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        let trimmed = raw.trim();
        let without_v = trimmed
            .strip_prefix('v')
            .or_else(|| trimmed.strip_prefix('V'))
            .unwrap_or(trimmed);

        // Ignore optional +build metadata per SemVer 2.0.0 precedence rules.
        let (before_build, _build) = match without_v.split_once('+') {
            Some((left, build)) => {
                if build.is_empty() {
                    return None;
                }
                (left, Some(build))
            }
            None => (without_v, None),
        };

        let (core, pre_str) = match before_build.split_once('-') {
            Some((left, pre)) => {
                if pre.is_empty() {
                    return None;
                }
                (left, Some(pre))
            }
            None => (before_build, None),
        };

        let mut parts = core.split('.');
        let major = parse_core_num(parts.next()?)?;
        let minor = parse_core_num(parts.next()?)?;
        let patch = parse_core_num(parts.next()?)?;
        if parts.next().is_some() {
            return None;
        }

        let mut pre_release = Vec::new();
        if let Some(pre) = pre_str {
            for seg in pre.split('.') {
                if seg.is_empty() || !seg.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-') {
                    return None;
                }
                if seg.bytes().all(|b| b.is_ascii_digit()) {
                    if seg.len() > 1 && seg.starts_with('0') {
                        return None;
                    }
                    let num = seg.parse::<u64>().ok()?;
                    pre_release.push(PreReleaseId::Numeric(num));
                } else {
                    pre_release.push(PreReleaseId::AlphaNum(seg.to_string()));
                }
            }
        }

        Some(Self {
            major,
            minor,
            patch,
            pre_release,
        })
    }
}

fn parse_core_num(s: &str) -> Option<u64> {
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    if s.len() > 1 && s.starts_with('0') {
        return None;
    }
    s.parse::<u64>().ok()
}

impl Ord for SemVer {
    fn cmp(&self, other: &Self) -> Ordering {
        match (self.major, self.minor, self.patch).cmp(&(other.major, other.minor, other.patch)) {
            Ordering::Equal => {}
            non_eq => return non_eq,
        }

        match (self.pre_release.is_empty(), other.pre_release.is_empty()) {
            (true, true) => Ordering::Equal,
            (true, false) => Ordering::Greater,
            (false, true) => Ordering::Less,
            (false, false) => self.pre_release.cmp(&other.pre_release),
        }
    }
}

impl PartialOrd for SemVer {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl fmt::Display for SemVer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}.{}", self.major, self.minor, self.patch)?;
        if !self.pre_release.is_empty() {
            f.write_str("-")?;
            for (idx, id) in self.pre_release.iter().enumerate() {
                if idx > 0 {
                    f.write_str(".")?;
                }
                write!(f, "{id}")?;
            }
        }
        Ok(())
    }
}

/// Subset of a GitHub Release asset object.
#[derive(Debug, Clone, Deserialize)]
pub struct GitHubAsset {
    pub name: String,
    pub browser_download_url: String,
}

/// Subset of a GitHub Release object returned by the GitHub REST API.
#[derive(Debug, Clone, Deserialize)]
pub struct GitHubRelease {
    pub tag_name: String,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub html_url: String,
    #[serde(default)]
    pub draft: bool,
    #[serde(default)]
    pub prerelease: bool,
    #[serde(default)]
    pub assets: Vec<GitHubAsset>,
}

/// Validated metadata for an available Nyxia release.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReleaseInfo {
    pub tag_name: String,
    pub title: String,
    pub html_url: String,
    pub prerelease: bool,
    pub asset_name: Option<String>,
    pub asset_download_url: Option<String>,
}

/// Result of comparing GitHub Releases against the installed Nyxia version.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UpdateCheckOutcome {
    UpToDate {
        installed: String,
        latest_tag: Option<String>,
    },
    UpdateAvailable(ReleaseInfo),
}

/// Select the highest valid release from `releases` newer than `installed`.
#[must_use]
pub fn select_latest_release(
    releases: &[GitHubRelease],
    installed: &SemVer,
    include_prereleases: bool,
    target_os: &str,
    target_arch: &str,
) -> UpdateCheckOutcome {
    let mut best: Option<(SemVer, &GitHubRelease)> = None;

    for release in releases {
        if release.draft {
            continue;
        }
        if release.prerelease && !include_prereleases {
            continue;
        }
        let Some(ver) = SemVer::parse(&release.tag_name) else {
            continue;
        };
        if !release.html_url.starts_with(RELEASES_URL_PREFIX)
            || validate_https_url(&release.html_url).is_err()
        {
            continue;
        }

        let replace = match &best {
            Some((best_ver, _)) => ver > *best_ver,
            None => true,
        };
        if replace {
            best = Some((ver, release));
        }
    }

    let Some((best_ver, best_release)) = best else {
        return UpdateCheckOutcome::UpToDate {
            installed: installed.to_string(),
            latest_tag: None,
        };
    };

    if best_ver <= *installed {
        return UpdateCheckOutcome::UpToDate {
            installed: installed.to_string(),
            latest_tag: Some(best_release.tag_name.clone()),
        };
    }

    let expected_suffix = match (target_os, target_arch) {
        ("windows", "x86_64") => Some("-windows-x86_64.zip"),
        ("linux", "x86_64") => Some("-linux-x86_64.tar.gz"),
        _ => None,
    };

    let matched_asset = expected_suffix.and_then(|suffix| {
        best_release.assets.iter().find(|asset| {
            asset.name.ends_with(suffix)
                && asset
                    .browser_download_url
                    .starts_with(RELEASES_DOWNLOAD_PREFIX)
                && validate_https_url(&asset.browser_download_url).is_ok()
        })
    });

    let title = best_release
        .name
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(&best_release.tag_name)
        .to_string();

    UpdateCheckOutcome::UpdateAvailable(ReleaseInfo {
        tag_name: best_release.tag_name.clone(),
        title,
        html_url: best_release.html_url.clone(),
        prerelease: best_release.prerelease,
        asset_name: matched_asset.map(|a| a.name.clone()),
        asset_download_url: matched_asset.map(|a| a.browser_download_url.clone()),
    })
}

/// Query GitHub Releases synchronously (intended to be called from a background thread).
pub fn check_for_updates_blocking(include_prereleases: bool) -> Result<UpdateCheckOutcome, String> {
    let installed_str = version::comparison_version();
    let installed = SemVer::parse(installed_str)
        .ok_or_else(|| format!("Invalid installed version `{installed_str}`"))?;

    let config = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(8)))
        .user_agent(format!("nyxia-app/{}", version::PKG_VERSION))
        .build();
    let agent: ureq::Agent = config.into();

    let releases: Vec<GitHubRelease> = agent
        .get(RELEASES_API_URL)
        .header("Accept", "application/vnd.github+json")
        .call()
        .map_err(|e| format_ureq_error(&e))?
        .body_mut()
        .read_json()
        .map_err(|e| format!("Failed to parse GitHub Releases response: {e}"))?;

    Ok(select_latest_release(
        &releases,
        &installed,
        include_prereleases,
        std::env::consts::OS,
        std::env::consts::ARCH,
    ))
}

fn format_ureq_error(err: &ureq::Error) -> String {
    match err {
        ureq::Error::StatusCode(403 | 429) => {
            "GitHub API rate limit reached. Try again later or open the Releases page.".to_string()
        }
        ureq::Error::StatusCode(404) => {
            "No published GitHub Releases found yet for this repository.".to_string()
        }
        ureq::Error::StatusCode(code) => format!("GitHub Releases returned HTTP {code}."),
        ureq::Error::Timeout(_) => {
            "Update check timed out after 8s. Check your network connection.".to_string()
        }
        _ => format!("Unable to reach GitHub Releases: {err}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_release(tag: &str, prerelease: bool, draft: bool) -> GitHubRelease {
        GitHubRelease {
            tag_name: tag.to_string(),
            name: Some(format!("Nyxia {tag}")),
            html_url: format!("https://github.com/jdominick05/nyxia/releases/tag/{tag}"),
            draft,
            prerelease,
            assets: vec![
                GitHubAsset {
                    name: format!("nyxia-{tag}-windows-x86_64.zip"),
                    browser_download_url: format!(
                        "https://github.com/jdominick05/nyxia/releases/download/{tag}/nyxia-{tag}-windows-x86_64.zip"
                    ),
                },
                GitHubAsset {
                    name: format!("nyxia-{tag}-linux-x86_64.tar.gz"),
                    browser_download_url: format!(
                        "https://github.com/jdominick05/nyxia/releases/download/{tag}/nyxia-{tag}-linux-x86_64.tar.gz"
                    ),
                },
            ],
        }
    }

    #[test]
    fn semver_ordering_matches_semver_2_0_0() {
        let versions = [
            "v0.1.0-alpha.1",
            "v0.1.0-alpha.2",
            "v0.1.0-alpha.10",
            "v0.1.0-beta.1",
            "v0.1.0",
            "v0.2.0-alpha.1",
        ];
        let parsed: Vec<SemVer> = versions
            .iter()
            .map(|v| SemVer::parse(v).expect("valid semver"))
            .collect();
        for pair in parsed.windows(2) {
            assert!(pair[0] < pair[1], "expected {} < {}", pair[0], pair[1]);
        }
    }

    #[test]
    fn semver_ignores_build_metadata_and_handles_v_prefix() {
        let a = SemVer::parse("V0.1.0-alpha.1+build.42").unwrap();
        let b = SemVer::parse("0.1.0-alpha.1").unwrap();
        assert_eq!(a, b);
        assert!(SemVer::parse("dev-1234abc").is_none());
        assert!(SemVer::parse("v01.0.0").is_none());
        assert!(SemVer::parse("v0.1.0-").is_none());
    }

    #[test]
    fn select_latest_release_skips_drafts_filters_prereleases_and_matches_platform_asset() {
        let installed = SemVer::parse("v0.1.0-alpha.1").unwrap();
        let releases = vec![
            sample_release("v0.3.0", false, true), // draft -> skip
            sample_release("v0.1.0-alpha.2", true, false),
            sample_release("v0.1.0-alpha.10", true, false),
        ];

        // With prereleases enabled, picks v0.1.0-alpha.10 and Windows asset.
        let outcome = select_latest_release(&releases, &installed, true, "windows", "x86_64");
        match outcome {
            UpdateCheckOutcome::UpdateAvailable(info) => {
                assert_eq!(info.tag_name, "v0.1.0-alpha.10");
                assert_eq!(
                    info.asset_name.as_deref(),
                    Some("nyxia-v0.1.0-alpha.10-windows-x86_64.zip")
                );
                assert!(info.asset_download_url.is_some());
            }
            other => panic!("expected UpdateAvailable, got {other:?}"),
        }

        // With prereleases disabled, all non-drafts are prereleases -> UpToDate.
        let stable_only = select_latest_release(&releases, &installed, false, "linux", "x86_64");
        assert!(matches!(
            stable_only,
            UpdateCheckOutcome::UpToDate {
                latest_tag: None,
                ..
            }
        ));
    }

    #[test]
    fn select_latest_release_rejects_untrusted_urls() {
        let installed = SemVer::parse("v0.1.0-alpha.1").unwrap();
        let mut evil = sample_release("v0.9.0", false, false);
        evil.html_url = "https://evil.example.com/releases/v0.9.0".to_string();
        let outcome = select_latest_release(&[evil], &installed, true, "linux", "x86_64");
        assert!(matches!(
            outcome,
            UpdateCheckOutcome::UpToDate {
                latest_tag: None,
                ..
            }
        ));

        let mut bad_asset = sample_release("v0.2.0", false, false);
        bad_asset.assets[0].browser_download_url =
            "https://evil.example.com/nyxia-v0.2.0-windows-x86_64.zip".to_string();
        let outcome = select_latest_release(&[bad_asset], &installed, true, "windows", "x86_64");
        match outcome {
            UpdateCheckOutcome::UpdateAvailable(info) => {
                assert_eq!(info.tag_name, "v0.2.0");
                assert_eq!(info.asset_name, None);
                assert_eq!(info.asset_download_url, None);
            }
            other => panic!("expected UpdateAvailable, got {other:?}"),
        }
    }
}
