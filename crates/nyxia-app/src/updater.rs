//! Pure-Rust SemVer 2.0.0 parser, FIPS 180-4 SHA-256 verifier,
//! GitHub Releases update checker, and atomic in-place updater.

use std::cmp::Ordering;
use std::fmt;
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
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
    pub checksums_download_url: Option<String>,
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

    let checksums_asset = best_release.assets.iter().find(|asset| {
        asset.name == "SHA256SUMS.txt"
            && asset
                .browser_download_url
                .starts_with(RELEASES_DOWNLOAD_PREFIX)
            && validate_https_url(&asset.browser_download_url).is_ok()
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
        checksums_download_url: checksums_asset.map(|a| a.browser_download_url.clone()),
    })
}

/// Query GitHub Releases synchronously (intended to be called from a background thread).
pub fn check_for_updates_blocking(include_prereleases: bool) -> Result<UpdateCheckOutcome, String> {
    let installed_str = version::comparison_version();
    let installed = SemVer::parse(installed_str)
        .ok_or_else(|| format!("Invalid installed version \"{installed_str}\"."))?;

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
            "Update check timed out after 8 seconds. Check your network connection.".to_string()
        }
        _ => format!("Unable to reach GitHub Releases: {err}"),
    }
}

const STAGING_DIR_NAME: &str = ".nyxia-update-staging";
const SHA256_CHUNK_SIZE: usize = 64 * 1024;
const CREATE_NO_WINDOW_FLAG: u32 = 0x0800_0000;

/// Compact, clean-room, pure-Rust FIPS 180-4 SHA-256 hasher.
#[derive(Debug, Clone)]
pub struct Sha256 {
    state: [u32; 8],
    buffer: [u8; 64],
    buffer_len: usize,
    total_len: u64,
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256 {
    const H_INIT: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];

    const K: [u32; 64] = [
        0x428a_2f98,
        0x7137_4491,
        0xb5c0_fbcf,
        0xe9b5_dba5,
        0x3956_c25b,
        0x59f1_11f1,
        0x923f_82a4,
        0xab1c_5ed5,
        0xd807_aa98,
        0x1283_5b01,
        0x2431_85be,
        0x550c_7dc3,
        0x72be_5d74,
        0x80de_b1fe,
        0x9bdc_06a7,
        0xc19b_f174,
        0xe49b_69c1,
        0xefbe_4786,
        0x0fc1_9dc6,
        0x240c_a1cc,
        0x2de9_2c6f,
        0x4a74_84aa,
        0x5cb0_a9dc,
        0x76f9_88da,
        0x983e_5152,
        0xa831_c66d,
        0xb003_27c8,
        0xbf59_7fc7,
        0xc6e0_0bf3,
        0xd5a7_9147,
        0x06ca_6351,
        0x1429_2967,
        0x27b7_0a85,
        0x2e1b_2138,
        0x4d2c_6dfc,
        0x5338_0d13,
        0x650a_7354,
        0x766a_0abb,
        0x81c2_c92e,
        0x9272_2c85,
        0xa2bf_e8a1,
        0xa81a_664b,
        0xc24b_8b70,
        0xc76c_51a3,
        0xd192_e819,
        0xd699_0624,
        0xf40e_3585,
        0x106a_a070,
        0x19a4_c116,
        0x1e37_6c08,
        0x2748_774c,
        0x34b0_bcb5,
        0x391c_0cb3,
        0x4ed8_aa4a,
        0x5b9c_ca4f,
        0x682e_6ff3,
        0x748f_82ee,
        0x78a5_636f,
        0x84c8_7814,
        0x8cc7_0208,
        0x90be_fffa,
        0xa450_6ceb,
        0xbef9_a3f7,
        0xc671_78f2,
    ];

    /// Create a new SHA-256 hasher.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            state: Self::H_INIT,
            buffer: [0u8; 64],
            buffer_len: 0,
            total_len: 0,
        }
    }

    /// Feed bytes into the SHA-256 hasher.
    pub fn update(&mut self, mut data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u64);

        if self.buffer_len > 0 {
            let need = 64 - self.buffer_len;
            if data.len() < need {
                self.buffer[self.buffer_len..self.buffer_len + data.len()].copy_from_slice(data);
                self.buffer_len += data.len();
                return;
            }
            self.buffer[self.buffer_len..64].copy_from_slice(&data[..need]);
            let block = self.buffer;
            self.compress(&block);
            self.buffer_len = 0;
            data = &data[need..];
        }

        while data.len() >= 64 {
            let block: [u8; 64] = data[..64].try_into().expect("64-byte slice");
            self.compress(&block);
            data = &data[64..];
        }

        if !data.is_empty() {
            self.buffer[..data.len()].copy_from_slice(data);
            self.buffer_len = data.len();
        }
    }

    /// Finalize the digest and return the 32-byte SHA-256 hash.
    #[must_use]
    pub fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.total_len.wrapping_mul(8);
        self.buffer[self.buffer_len] = 0x80;
        self.buffer_len += 1;

        if self.buffer_len > 56 {
            self.buffer[self.buffer_len..64].fill(0);
            let block = self.buffer;
            self.compress(&block);
            self.buffer_len = 0;
        }

        self.buffer[self.buffer_len..56].fill(0);
        self.buffer[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let block = self.buffer;
        self.compress(&block);

        let mut out = [0u8; 32];
        for (i, word) in self.state.iter().enumerate() {
            out[i * 4..(i + 1) * 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    /// Finalize the digest and return a lowercase 64-character hex string.
    #[must_use]
    pub fn finalize_hex(self) -> String {
        let digest = self.finalize();
        let mut hex = String::with_capacity(64);
        for byte in digest {
            use std::fmt::Write as _;
            let _ = write!(hex, "{byte:02x}");
        }
        hex
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for (i, chunk) in block.chunks_exact(4).enumerate() {
            w[i] = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(Self::K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        self.state[0] = self.state[0].wrapping_add(a);
        self.state[1] = self.state[1].wrapping_add(b);
        self.state[2] = self.state[2].wrapping_add(c);
        self.state[3] = self.state[3].wrapping_add(d);
        self.state[4] = self.state[4].wrapping_add(e);
        self.state[5] = self.state[5].wrapping_add(f);
        self.state[6] = self.state[6].wrapping_add(g);
        self.state[7] = self.state[7].wrapping_add(h);
    }
}

/// Compute the lowercase hex SHA-256 digest of a file by streaming 64 KiB chunks.
pub fn sha256_file(path: &Path) -> Result<String, String> {
    let mut file = File::open(path).map_err(|e| {
        format!(
            "Failed to open \"{}\" for SHA-256 verification: {e}",
            path.display()
        )
    })?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; SHA256_CHUNK_SIZE];
    loop {
        let n = file.read(&mut buf).map_err(|e| {
            format!(
                "Failed to read \"{}\" for SHA-256 verification: {e}",
                path.display()
            )
        })?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.finalize_hex())
}

/// Parse a `SHA256SUMS.txt` manifest and return the expected lowercase 64-hex
/// SHA-256 digest for `asset_filename`.
pub fn parse_sha256sums_for_asset(sums_text: &str, asset_filename: &str) -> Result<String, String> {
    for (idx, raw_line) in sums_text.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let Some((hash_part, rest)) = line.split_once(char::is_whitespace) else {
            return Err(format!(
                "Malformed SHA256SUMS.txt line {}: missing separator.",
                idx + 1
            ));
        };
        if hash_part.len() != 64 || !hash_part.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(format!(
                "Malformed SHA-256 digest on SHA256SUMS.txt line {}.",
                idx + 1
            ));
        }
        let trimmed_rest = rest.trim_start();
        let entry_name = trimmed_rest
            .strip_prefix('*')
            .unwrap_or(trimmed_rest)
            .strip_prefix("./")
            .unwrap_or_else(|| trimmed_rest.strip_prefix('*').unwrap_or(trimmed_rest));
        if entry_name == asset_filename {
            return Ok(hash_part.to_ascii_lowercase());
        }
    }

    Err(format!(
        "Asset \"{asset_filename}\" not found in SHA256SUMS.txt."
    ))
}

fn constant_time_eq_hex(a: &str, b: &str) -> bool {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    if ab.len() != bb.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in ab.iter().zip(bb.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

/// High-level stage of an in-place update installation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UpdateInstallStage {
    Preparing,
    DownloadingChecksums,
    DownloadingArchive,
    VerifyingChecksum,
    Extracting,
    ReplacingFiles,
    Complete,
}

/// Live progress snapshot emitted by [`apply_update_in_place`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UpdateInstallProgress {
    pub stage: UpdateInstallStage,
    pub bytes_downloaded: u64,
    pub bytes_total: Option<u64>,
    pub status_text: String,
}

impl UpdateInstallProgress {
    /// Progress fraction in `0.0..=1.0` for UI progress bars.
    #[must_use]
    pub fn fraction(&self) -> f32 {
        match self.stage {
            UpdateInstallStage::Preparing => 0.02,
            UpdateInstallStage::DownloadingChecksums => 0.05,
            UpdateInstallStage::DownloadingArchive => {
                if let Some(total) = self.bytes_total
                    && total > 0
                {
                    let dl = (self.bytes_downloaded as f64 / total as f64).clamp(0.0, 1.0);
                    (0.05 + dl * 0.70) as f32
                } else {
                    0.35
                }
            }
            UpdateInstallStage::VerifyingChecksum => 0.80,
            UpdateInstallStage::Extracting => 0.88,
            UpdateInstallStage::ReplacingFiles => 0.95,
            UpdateInstallStage::Complete => 1.0,
        }
    }
}

struct StagingCleanupGuard(PathBuf);

impl Drop for StagingCleanupGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Silently remove leftover `.old` executable and `.nyxia-update-staging/`
/// artifacts next to the running binary on GUI startup.
pub fn cleanup_previous_update_artifacts() {
    let Ok(current_exe) = std::env::current_exe() else {
        return;
    };
    let Some(exe_dir) = current_exe.parent() else {
        return;
    };
    if let Some(exe_name) = current_exe.file_name() {
        let old_path = exe_dir.join(format!("{}.old", exe_name.to_string_lossy()));
        let _ = fs::remove_file(old_path);
    }
    let staging_dir = exe_dir.join(STAGING_DIR_NAME);
    if staging_dir.exists() {
        let _ = fs::remove_dir_all(staging_dir);
    }
}

/// Download, SHA-256 verify, extract, and atomically install `info` in-place
/// beside `std::env::current_exe()`, returning the updated executable path for relaunch.
pub fn apply_update_in_place(
    info: &ReleaseInfo,
    progress: impl Fn(UpdateInstallProgress),
) -> Result<PathBuf, String> {
    let asset_name = info
        .asset_name
        .as_deref()
        .ok_or_else(|| "No release archive available for this platform.".to_string())?;
    let asset_url = info
        .asset_download_url
        .as_deref()
        .ok_or_else(|| "No release archive download URL available.".to_string())?;
    let checksums_url = info.checksums_download_url.as_deref().ok_or_else(|| {
        "Release is missing SHA256SUMS.txt; refusing unverified update.".to_string()
    })?;

    validate_release_download_url(asset_url)?;
    validate_release_download_url(checksums_url)?;

    let current_exe =
        std::env::current_exe().map_err(|e| format!("Failed to locate current executable: {e}"))?;
    let exe_dir = current_exe
        .parent()
        .ok_or_else(|| "Executable has no parent directory.".to_string())?;

    progress(UpdateInstallProgress {
        stage: UpdateInstallStage::Preparing,
        bytes_downloaded: 0,
        bytes_total: None,
        status_text: "Checking install directory permissions...".to_string(),
    });
    ensure_dir_writable(exe_dir)?;

    let staging_dir = exe_dir.join(STAGING_DIR_NAME);
    if staging_dir.exists() {
        fs::remove_dir_all(&staging_dir)
            .map_err(|e| format!("Failed to clear previous update staging directory: {e}"))?;
    }
    fs::create_dir_all(&staging_dir)
        .map_err(|e| format!("Failed to create update staging directory: {e}"))?;
    let _staging_guard = StagingCleanupGuard(staging_dir.clone());

    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(180)))
        .user_agent(format!("nyxia-app/{}", version::PKG_VERSION))
        .build()
        .into();

    progress(UpdateInstallProgress {
        stage: UpdateInstallStage::DownloadingChecksums,
        bytes_downloaded: 0,
        bytes_total: None,
        status_text: "Downloading SHA256SUMS.txt...".to_string(),
    });
    let sums_text = agent
        .get(checksums_url)
        .call()
        .map_err(|e| format_ureq_error(&e))?
        .body_mut()
        .read_to_string()
        .map_err(|e| format!("Failed to read SHA256SUMS.txt: {e}"))?;
    let expected_sha256 = parse_sha256sums_for_asset(&sums_text, asset_name)?;

    let archive_path = staging_dir.join(asset_name);
    download_file_with_progress(&agent, asset_url, &archive_path, &progress)?;

    progress(UpdateInstallProgress {
        stage: UpdateInstallStage::VerifyingChecksum,
        bytes_downloaded: 0,
        bytes_total: None,
        status_text: "Verifying SHA-256 checksum...".to_string(),
    });
    let actual_sha256 = sha256_file(&archive_path)?;
    if !constant_time_eq_hex(&actual_sha256, &expected_sha256) {
        return Err(format!(
            "SHA-256 verification failed for {asset_name}: expected {expected_sha256}, got {actual_sha256}. Update aborted."
        ));
    }

    progress(UpdateInstallProgress {
        stage: UpdateInstallStage::Extracting,
        bytes_downloaded: 0,
        bytes_total: None,
        status_text: "Extracting verified release archive...".to_string(),
    });
    let extracted_dir = staging_dir.join("extracted");
    fs::create_dir_all(&extracted_dir)
        .map_err(|e| format!("Failed to create extraction directory: {e}"))?;
    extract_archive(&archive_path, &extracted_dir)?;
    validate_extracted_tree(&extracted_dir)?;

    let exe_filename =
        current_exe
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(if cfg!(windows) {
                "nyxia-app.exe"
            } else {
                "nyxia-app"
            });
    let package_root = locate_package_root(&extracted_dir, exe_filename)?;

    progress(UpdateInstallProgress {
        stage: UpdateInstallStage::ReplacingFiles,
        bytes_downloaded: 0,
        bytes_total: None,
        status_text: "Installing update...".to_string(),
    });
    install_from_extracted_package(&package_root, &current_exe)?;

    progress(UpdateInstallProgress {
        stage: UpdateInstallStage::Complete,
        bytes_downloaded: 1,
        bytes_total: Some(1),
        status_text: "Update installed. Relaunching...".to_string(),
    });

    Ok(current_exe)
}

fn validate_release_download_url(url: &str) -> Result<(), String> {
    if !url.starts_with(RELEASES_DOWNLOAD_PREFIX) {
        return Err(format!(
            "Untrusted release download URL \"{url}\" (must start with {RELEASES_DOWNLOAD_PREFIX})."
        ));
    }
    validate_https_url(url).map(|_| ())
}

fn ensure_dir_writable(dir: &Path) -> Result<(), String> {
    let probe_path = dir.join(format!(".nyxia-write-probe-{}", std::process::id()));
    let mut file = File::create(&probe_path).map_err(|e| {
        format!(
            "Install directory \"{}\" is not writable ({e}). Move Nyxia to a user-writable folder.",
            dir.display()
        )
    })?;
    file.write_all(b"ok")
        .and_then(|()| file.flush())
        .map_err(|e| {
            format!(
                "Failed to write permission probe in \"{}\": {e}",
                dir.display()
            )
        })?;
    drop(file);
    let _ = fs::remove_file(&probe_path);
    Ok(())
}

fn download_file_with_progress(
    agent: &ureq::Agent,
    url: &str,
    dest_path: &Path,
    progress: &impl Fn(UpdateInstallProgress),
) -> Result<(), String> {
    let mut response = agent.get(url).call().map_err(|e| format_ureq_error(&e))?;
    let total_bytes = response
        .headers()
        .get("content-length")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.trim().parse::<u64>().ok());

    let mut out = File::create(dest_path)
        .map_err(|e| format!("Failed to create \"{}\": {e}", dest_path.display()))?;
    let mut reader = response.body_mut().as_reader();
    let mut buf = vec![0u8; SHA256_CHUNK_SIZE];
    let mut downloaded: u64 = 0;

    loop {
        let n = reader
            .read(&mut buf)
            .map_err(|e| format!("Download interrupted: {e}"))?;
        if n == 0 {
            break;
        }
        out.write_all(&buf[..n])
            .map_err(|e| format!("Failed to write downloaded archive: {e}"))?;
        downloaded = downloaded.saturating_add(n as u64);
        let pct_text = match total_bytes {
            Some(total) if total > 0 => {
                let pct = ((downloaded as f64 / total as f64) * 100.0).clamp(0.0, 100.0);
                format!("Downloading update... {pct:.0}%")
            }
            _ => format!("Downloading update... {} KiB", downloaded / 1024),
        };
        progress(UpdateInstallProgress {
            stage: UpdateInstallStage::DownloadingArchive,
            bytes_downloaded: downloaded,
            bytes_total: total_bytes,
            status_text: pct_text,
        });
    }
    out.flush()
        .map_err(|e| format!("Failed to flush downloaded archive: {e}"))?;
    Ok(())
}

fn extract_archive(archive_path: &Path, extracted_dir: &Path) -> Result<(), String> {
    #[cfg(windows)]
    let output = {
        use std::os::windows::process::CommandExt;
        Command::new("tar.exe")
            .arg("-xf")
            .arg(archive_path)
            .arg("-C")
            .arg(extracted_dir)
            .creation_flags(CREATE_NO_WINDOW_FLAG)
            .output()
            .map_err(|e| format!("Failed to launch tar.exe: {e}"))?
    };

    #[cfg(not(windows))]
    let output = Command::new("tar")
        .arg("-xzf")
        .arg(archive_path)
        .arg("-C")
        .arg(extracted_dir)
        .output()
        .map_err(|e| format!("Failed to launch tar: {e}"))?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let code = output
            .status
            .code()
            .map_or_else(|| "unknown".to_string(), |c| c.to_string());
        return Err(format!(
            "Archive extraction failed (exit code {code}): {}",
            stderr.trim()
        ));
    }
    Ok(())
}

fn validate_extracted_tree(root: &Path) -> Result<(), String> {
    let canon_root = fs::canonicalize(root).map_err(|e| {
        format!(
            "Failed to canonicalize staging root \"{}\": {e}",
            root.display()
        )
    })?;
    validate_extracted_tree_inner(&canon_root, root)
}

fn validate_extracted_tree_inner(canon_root: &Path, dir: &Path) -> Result<(), String> {
    let entries = fs::read_dir(dir).map_err(|e| {
        format!(
            "Failed to inspect extracted directory \"{}\": {e}",
            dir.display()
        )
    })?;
    for entry_res in entries {
        let entry = entry_res.map_err(|e| {
            format!(
                "Failed to read extracted entry in \"{}\": {e}",
                dir.display()
            )
        })?;
        let file_name = entry.file_name();
        let name_str = file_name.to_string_lossy();
        if name_str == "." || name_str == ".." || name_str.contains('/') || name_str.contains('\\')
        {
            return Err(format!("Unsafe extracted entry name \"{name_str}\"."));
        }
        let path = entry.path();
        let meta = fs::symlink_metadata(&path).map_err(|e| {
            format!(
                "Failed to inspect extracted entry \"{}\": {e}",
                path.display()
            )
        })?;
        if meta.file_type().is_symlink() {
            return Err(format!(
                "Refusing symlink \"{}\" inside extracted update archive.",
                path.display()
            ));
        }
        let canon_entry = fs::canonicalize(&path).map_err(|e| {
            format!(
                "Failed to canonicalize extracted entry \"{}\": {e}",
                path.display()
            )
        })?;
        if !canon_entry.starts_with(canon_root) {
            return Err(format!(
                "Extracted entry \"{}\" escapes staging directory.",
                path.display()
            ));
        }
        if meta.is_dir() {
            validate_extracted_tree_inner(canon_root, &path)?;
        }
    }
    Ok(())
}

fn locate_package_root(extracted_dir: &Path, exe_filename: &str) -> Result<PathBuf, String> {
    if extracted_dir.join(exe_filename).is_file() {
        return Ok(extracted_dir.to_path_buf());
    }

    let entries = fs::read_dir(extracted_dir)
        .map_err(|e| format!("Failed to scan extracted directory: {e}"))?;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() && path.join(exe_filename).is_file() {
            return Ok(path);
        }
    }

    Err(format!(
        "Extracted release archive does not contain \"{exe_filename}\"."
    ))
}

fn install_from_extracted_package(package_root: &Path, target_exe: &Path) -> Result<(), String> {
    let exe_dir = target_exe
        .parent()
        .ok_or_else(|| "Target executable has no parent directory.".to_string())?;
    let exe_name = target_exe
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| "Target executable has an invalid filename.".to_string())?;

    let new_exe = package_root.join(exe_name);
    if !new_exe.is_file() {
        return Err(format!(
            "Extracted package is missing \"{}\".",
            new_exe.display()
        ));
    }

    replace_running_executable(&new_exe, target_exe)?;

    let pack_name = if cfg!(windows) {
        "nyxia-pack.exe"
    } else {
        "nyxia-pack"
    };
    let companion_binaries = [pack_name];
    for rel in companion_binaries {
        let src = package_root.join(rel);
        if src.is_file() {
            install_companion_file(&src, &exe_dir.join(rel), true)?;
        }
    }

    let companion_files = [
        "titles/nyxia-bench.szvd",
        "LICENSE",
        "README.md",
        "THIRD_PARTY.md",
    ];
    for rel in companion_files {
        let src = package_root.join(rel);
        if src.is_file() {
            install_companion_file(&src, &exe_dir.join(rel), false)?;
        }
    }

    Ok(())
}

fn replace_running_executable(new_exe: &Path, target_exe: &Path) -> Result<(), String> {
    let exe_dir = target_exe
        .parent()
        .ok_or_else(|| "Target executable has no parent directory.".to_string())?;
    let exe_name = target_exe
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| "Target executable has an invalid filename.".to_string())?;

    #[cfg(windows)]
    {
        let old_backup = exe_dir.join(format!("{exe_name}.old"));
        if let Err(err) = fs::remove_file(&old_backup)
            && err.kind() != io::ErrorKind::NotFound
        {
            return Err(format!(
                "Failed to remove previous backup \"{}\": {err}",
                old_backup.display()
            ));
        }

        let had_existing = target_exe.exists();
        if had_existing {
            fs::rename(target_exe, &old_backup).map_err(|e| {
                format!(
                    "Failed to rename running executable \"{}\" -> \"{}\": {e}",
                    target_exe.display(),
                    old_backup.display()
                )
            })?;
        }

        if let Err(copy_err) = fs::copy(new_exe, target_exe) {
            if had_existing {
                let _ = fs::rename(&old_backup, target_exe);
            }
            return Err(format!(
                "Failed to copy new executable to \"{}\": {copy_err}",
                target_exe.display()
            ));
        }
        Ok(())
    }

    #[cfg(not(windows))]
    {
        let staged_new = exe_dir.join(format!(".{exe_name}.new"));
        fs::copy(new_exe, &staged_new).map_err(|e| {
            format!(
                "Failed to stage new executable \"{}\": {e}",
                staged_new.display()
            )
        })?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let perms = fs::Permissions::from_mode(0o755);
            if let Err(e) = fs::set_permissions(&staged_new, perms) {
                let _ = fs::remove_file(&staged_new);
                return Err(format!(
                    "Failed to set executable permissions on \"{}\": {e}",
                    staged_new.display()
                ));
            }
        }
        if let Err(e) = fs::rename(&staged_new, target_exe) {
            let _ = fs::remove_file(&staged_new);
            return Err(format!(
                "Failed to atomically replace \"{}\": {e}",
                target_exe.display()
            ));
        }
        Ok(())
    }
}

fn install_companion_file(src: &Path, dst: &Path, executable: bool) -> Result<(), String> {
    let Some(parent) = dst.parent() else {
        return Err(format!(
            "Companion path \"{}\" has no parent.",
            dst.display()
        ));
    };
    fs::create_dir_all(parent)
        .map_err(|e| format!("Failed to create directory \"{}\": {e}", parent.display()))?;
    let file_name = dst
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| format!("Invalid companion filename \"{}\".", dst.display()))?;
    let tmp = parent.join(format!(".{file_name}.tmp"));
    fs::copy(src, &tmp).map_err(|e| format!("Failed to stage \"{}\": {e}", dst.display()))?;
    #[cfg(unix)]
    if executable {
        use std::os::unix::fs::PermissionsExt;
        let perms = fs::Permissions::from_mode(0o755);
        if let Err(e) = fs::set_permissions(&tmp, perms) {
            let _ = fs::remove_file(&tmp);
            return Err(format!(
                "Failed to set permissions on \"{}\": {e}",
                tmp.display()
            ));
        }
    }
    #[cfg(not(unix))]
    let _ = executable;
    if let Err(e) = fs::rename(&tmp, dst) {
        let _ = fs::remove_file(&tmp);
        return Err(format!("Failed to install \"{}\": {e}", dst.display()));
    }
    Ok(())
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
                GitHubAsset {
                    name: "SHA256SUMS.txt".to_string(),
                    browser_download_url: format!(
                        "https://github.com/jdominick05/nyxia/releases/download/{tag}/SHA256SUMS.txt"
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
                assert!(info.checksums_download_url.is_some());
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
        bad_asset.assets[2].browser_download_url =
            "https://evil.example.com/SHA256SUMS.txt".to_string();
        let outcome = select_latest_release(&[bad_asset], &installed, true, "windows", "x86_64");
        match outcome {
            UpdateCheckOutcome::UpdateAvailable(info) => {
                assert_eq!(info.tag_name, "v0.2.0");
                assert_eq!(info.asset_name, None);
                assert_eq!(info.asset_download_url, None);
                assert_eq!(info.checksums_download_url, None);
            }
            other => panic!("expected UpdateAvailable, got {other:?}"),
        }
    }

    #[test]
    fn sha256_matches_nist_fips_180_4_vectors() {
        let mut h_empty = Sha256::new();
        h_empty.update(b"");
        assert_eq!(
            h_empty.finalize_hex(),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );

        let mut h_abc = Sha256::new();
        h_abc.update(b"abc");
        assert_eq!(
            h_abc.finalize_hex(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );

        let mut h_448 = Sha256::new();
        h_448.update(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq");
        assert_eq!(
            h_448.finalize_hex(),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );

        let mut h_1mb = Sha256::new();
        let chunk = vec![b'a'; 1000];
        for _ in 0..1000 {
            h_1mb.update(&chunk);
        }
        assert_eq!(
            h_1mb.finalize_hex(),
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
        );
    }

    #[test]
    fn parse_sha256sums_handles_standard_and_binary_modes_and_rejects_malformed() {
        let valid = concat!(
            "BA7816BF8F01CFEA414140DE5DAE2223B00361A396177A9CB410FF61F20015AD  nyxia-v0.2.0-windows-x86_64.zip\n",
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1 *nyxia-v0.2.0-linux-x86_64.tar.gz\n",
        );
        assert_eq!(
            parse_sha256sums_for_asset(valid, "nyxia-v0.2.0-windows-x86_64.zip").unwrap(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            parse_sha256sums_for_asset(valid, "nyxia-v0.2.0-linux-x86_64.tar.gz").unwrap(),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        assert!(parse_sha256sums_for_asset(valid, "missing.zip").is_err());

        let malformed_hash = "zzzz  nyxia-v0.2.0-windows-x86_64.zip\n";
        assert!(
            parse_sha256sums_for_asset(malformed_hash, "nyxia-v0.2.0-windows-x86_64.zip").is_err()
        );
    }

    #[test]
    fn sha256_file_and_constant_time_compare_detects_mismatch() {
        let dir = std::env::temp_dir().join(format!("nyxia-sha-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let file_path = dir.join("sample.bin");
        fs::write(&file_path, b"abc").unwrap();

        let digest = sha256_file(&file_path).unwrap();
        assert!(constant_time_eq_hex(
            &digest,
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        ));
        assert!(!constant_time_eq_hex(
            &digest,
            "0000000000000000000000000000000000000000000000000000000000000000"
        ));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn staged_package_install_swaps_binaries_and_preserves_user_data() {
        let root =
            std::env::temp_dir().join(format!("nyxia-update-swap-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let install_dir = root.join("install");
        let extracted_dir = root.join("extracted");
        let nested = extracted_dir.join("nyxia-v0.2.0-portable");
        fs::create_dir_all(&install_dir).unwrap();
        fs::create_dir_all(nested.join("titles")).unwrap();

        let exe_name = if cfg!(windows) {
            "nyxia-app.exe"
        } else {
            "nyxia-app"
        };
        let pack_name = if cfg!(windows) {
            "nyxia-pack.exe"
        } else {
            "nyxia-pack"
        };

        let target_exe = install_dir.join(exe_name);
        fs::write(&target_exe, b"old-app-binary").unwrap();
        fs::write(install_dir.join("nyxia-config.json"), b"{\"keep\":true}").unwrap();
        fs::create_dir_all(install_dir.join("cover-cache")).unwrap();
        fs::write(install_dir.join("cover-cache/art.png"), b"png").unwrap();

        fs::write(nested.join(exe_name), b"new-app-binary").unwrap();
        fs::write(nested.join(pack_name), b"new-pack-binary").unwrap();
        fs::write(nested.join("titles/nyxia-bench.szvd"), b"new-bench").unwrap();
        fs::write(nested.join("LICENSE"), b"AGPL-3.0").unwrap();

        validate_extracted_tree(&extracted_dir).unwrap();
        let pkg_root = locate_package_root(&extracted_dir, exe_name).unwrap();
        assert_eq!(pkg_root, nested);

        install_from_extracted_package(&pkg_root, &target_exe).unwrap();

        assert_eq!(fs::read(&target_exe).unwrap(), b"new-app-binary");
        assert_eq!(
            fs::read(install_dir.join(pack_name)).unwrap(),
            b"new-pack-binary"
        );
        assert_eq!(
            fs::read(install_dir.join("titles/nyxia-bench.szvd")).unwrap(),
            b"new-bench"
        );
        assert_eq!(fs::read(install_dir.join("LICENSE")).unwrap(), b"AGPL-3.0");
        // User config & cover art cache are never touched.
        assert_eq!(
            fs::read(install_dir.join("nyxia-config.json")).unwrap(),
            b"{\"keep\":true}"
        );
        assert_eq!(
            fs::read(install_dir.join("cover-cache/art.png")).unwrap(),
            b"png"
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn replace_running_executable_rolls_back_on_missing_source() {
        let root = std::env::temp_dir().join(format!("nyxia-rollback-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();

        let target_exe = root.join("nyxia-app.exe");
        fs::write(&target_exe, b"original-binary").unwrap();
        let missing_new = root.join("does-not-exist.exe");

        let res = replace_running_executable(&missing_new, &target_exe);
        assert!(res.is_err());
        assert_eq!(fs::read(&target_exe).unwrap(), b"original-binary");

        let _ = fs::remove_dir_all(&root);
    }

    #[cfg(unix)]
    #[test]
    fn validate_extracted_tree_rejects_symlinks() {
        let root = std::env::temp_dir().join(format!("nyxia-symlink-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        let link_path = root.join("escape");
        std::os::unix::fs::symlink("/etc/passwd", &link_path).unwrap();

        let err = validate_extracted_tree(&root).expect_err("symlink must be rejected");
        assert!(err.contains("symlink"));
        let _ = fs::remove_dir_all(&root);
    }
}
