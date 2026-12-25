use std::ffi::{OsStr, OsString};
use std::fs::File;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use anyhow::Result;
use gantry_host::vkhost::{PipelineCacheInitStatus, PipelineCacheRejectReason};

use crate::boot_summary::{
    PipelineCacheSummary, VkPipelineFeedbackSummary, ends_with_path_separator, write_bytes_atomic,
};

/// Privacy-safe outcome of attempting to load a persistent `VkPipelineCache` file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PipelineCacheLoadOutcome {
    /// The cache file existed and was read into memory.
    Loaded,
    /// No cache file existed at the requested path (for example, on first run).
    Missing,
    /// Reading or validating the cache file failed; starting from an empty cache.
    ReadFailed,
}

impl PipelineCacheLoadOutcome {
    /// Return the stable `snake_case` token used in diagnostics and summary JSON.
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Loaded => "loaded",
            Self::Missing => "missing",
            Self::ReadFailed => "read_failed",
        }
    }
}

/// Map a [`PipelineCacheRejectReason`] to its stable `snake_case` diagnostic token.
pub(crate) const fn pipeline_cache_reject_reason_str(
    reason: PipelineCacheRejectReason,
) -> &'static str {
    match reason {
        PipelineCacheRejectReason::TooShort => "too_short",
        PipelineCacheRejectReason::InvalidHeaderSize => "invalid_header_size",
        PipelineCacheRejectReason::InvalidHeaderVersion => "invalid_header_version",
        PipelineCacheRejectReason::VendorMismatch => "vendor_mismatch",
        PipelineCacheRejectReason::DeviceMismatch => "device_mismatch",
        PipelineCacheRejectReason::UuidMismatch => "uuid_mismatch",
    }
}

/// Map a [`PipelineCacheInitStatus`] to its stable `snake_case` diagnostic token.
pub(crate) const fn pipeline_cache_init_status_str(
    status: PipelineCacheInitStatus,
) -> &'static str {
    match status {
        PipelineCacheInitStatus::NotSupplied => "not_supplied",
        PipelineCacheInitStatus::EmptySupplied => "empty_supplied",
        PipelineCacheInitStatus::Accepted { .. } => "accepted",
        PipelineCacheInitStatus::HeaderRejectedFallback { .. } => "header_rejected_fallback",
        PipelineCacheInitStatus::DriverRejectedFallback { .. } => "driver_rejected_fallback",
    }
}

fn format_opt_display<T: std::fmt::Display>(value: Option<T>) -> String {
    match value {
        Some(v) => v.to_string(),
        None => "none".to_string(),
    }
}

/// Format a concise, privacy-safe stderr diagnostic line for a [`PipelineCacheSummary`].
///
/// Never includes host file paths, driver strings, or UUID bytes.
pub(crate) fn format_pipeline_cache_init_diagnostic(summary: &PipelineCacheSummary) -> String {
    let mut line = format!(
        "[nyxia-app] pipeline_cache init status={} supplied_bytes={} post_init_bytes={} empty_baseline_bytes={} driver_retained_data={} replaced_with_empty={}",
        summary.status,
        summary.supplied_bytes,
        format_opt_display(summary.post_init_bytes),
        format_opt_display(summary.empty_baseline_bytes),
        format_opt_display(summary.driver_retained_data),
        summary.replaced_with_empty,
    );
    if let Some(reason) = &summary.reject_reason {
        line.push_str(&format!(" reject_reason={reason}"));
    }
    if let Some(vk_result) = summary.vk_result {
        line.push_str(&format!(" vk_result={vk_result}"));
    }
    line.push_str(&format!(" load_outcome={}", summary.load_outcome));
    line
}

/// PCI vendor ID for AMD GPUs.
const AMD_PCI_VENDOR_ID: u32 = 0x1002;

/// Expected lowercase Windows executable basename for `VkPipelineCache` key stability on AMD.
const CANONICAL_WINDOWS_EXE_NAME: &str = "nyxia-app.exe";

/// Minimum number of graphics pipelines with valid driver creation feedback before flagging a
/// `0`-hit run against a retained `VkPipelineCache` as a possible key mismatch.
const PIPELINE_CACHE_ZERO_HIT_MIN_GRAPHICS: u64 = 20;

/// Fixed, privacy-safe warning emitted on Windows AMD when the executable basename differs from
/// exact lowercase `nyxia-app.exe` while a non-empty `VkPipelineCache` is supplied.
const AMD_NON_CANONICAL_EXE_BASENAME_WARNING: &str = "[nyxia-app] pipeline_cache warning: non-canonical executable basename on AMD; AMD's Windows Vulkan driver keys VkPipelineCache entries case-sensitively by executable basename, so names other than lowercase `nyxia-app.exe` miss and bloat the cache (archive builds in subdirectories such as `builds/<tag>/nyxia-app.exe`)";

/// Return a privacy-safe startup warning when running on an AMD GPU with a non-empty
/// `VkPipelineCache` and an executable basename other than exact lowercase `nyxia-app.exe`.
///
/// AMD's Windows Vulkan driver hashes the case-sensitive executable basename into every
/// `VkPipelineCache` lookup key, causing 0% cross-run hits and duplicate cache bloat whenever the
/// executable is renamed or cased differently. Never echoes the actual executable name or any host
/// path.
#[cfg_attr(not(any(windows, test)), allow(dead_code))]
pub(crate) fn amd_exe_basename_pipeline_cache_warning(
    vendor_id: u32,
    supplied_bytes: usize,
    exe_file_name: Option<&OsStr>,
) -> Option<&'static str> {
    if vendor_id != AMD_PCI_VENDOR_ID || supplied_bytes == 0 {
        return None;
    }
    if exe_file_name == Some(OsStr::new(CANONICAL_WINDOWS_EXE_NAME)) {
        return None;
    }
    Some(AMD_NON_CANONICAL_EXE_BASENAME_WARNING)
}

/// Inspect the current process executable basename on Windows and return a privacy-safe warning
/// if running on an AMD GPU with a non-empty `VkPipelineCache` and a non-canonical basename.
#[cfg(windows)]
pub(crate) fn current_exe_amd_pipeline_cache_warning(
    vendor_id: u32,
    supplied_bytes: usize,
) -> Option<&'static str> {
    let exe_path = std::env::current_exe().ok();
    let exe_file_name = exe_path.as_deref().and_then(Path::file_name);
    amd_exe_basename_pipeline_cache_warning(vendor_id, supplied_bytes, exe_file_name)
}

/// Format a privacy-safe warning when a driver-retained `VkPipelineCache` reports `0` graphics
/// pipeline cache hits across a significant batch of graphics pipeline creations.
///
/// Phrased as a *possible* key mismatch because an all-new workload against a retained cache can
/// legitimately produce zero hits.
pub(crate) fn format_pipeline_cache_zero_hit_warning(
    driver_retained_data: Option<bool>,
    feedback: &VkPipelineFeedbackSummary,
) -> Option<String> {
    if driver_retained_data != Some(true)
        || feedback.feedback_valid_graphics < PIPELINE_CACHE_ZERO_HIT_MIN_GRAPHICS
        || feedback.feedback_cache_hit_graphics != 0
    {
        return None;
    }
    Some(format!(
        "[nyxia-app] pipeline_cache warning: possible VkPipelineCache key mismatch (driver_retained_data=true feedback_valid_graphics={} feedback_cache_hit_graphics=0); verify executable basename (`nyxia-app.exe` on Windows AMD) and driver cache environment variables",
        feedback.feedback_valid_graphics,
    ))
}

/// Target maximum serialized `VkPipelineCache` size in bytes (8 GiB).
const MAX_PIPELINE_CACHE_BYTES_U64: u64 = 8 * 1024 * 1024 * 1024;

/// Maximum scratch buffer size used when reading a serialized `VkPipelineCache` in chunks.
const READ_CHUNK_BYTES: usize = 1024 * 1024;

/// Privacy-safe warning returned when memory reservation fails while loading a cache.
const OOM_LOAD_WARNING: &str = "insufficient memory to load pipeline cache; starting empty";

const fn max_pipeline_cache_bytes_usize() -> usize {
    if MAX_PIPELINE_CACHE_BYTES_U64 > usize::MAX as u64 {
        usize::MAX
    } else {
        MAX_PIPELINE_CACHE_BYTES_U64 as usize
    }
}

/// Maximum serialized `VkPipelineCache` size accepted on load and save (8 GiB on 64-bit targets,
/// clamped to `usize::MAX` on narrower pointer widths).
pub(crate) const MAX_PIPELINE_CACHE_BYTES: usize = max_pipeline_cache_bytes_usize();

/// Environment variable overriding (or disabling) the default GUI pipeline cache path.
pub(crate) const PIPELINE_CACHE_ENV: &str = "NYXIA_PIPELINE_CACHE";

/// File name used under the platform user cache directory for GUI sessions.
const CACHE_SUBDIR: &str = "nyxia";
const CACHE_FILE_NAME: &str = "vk_pipeline_cache.bin";

/// Load serialized `VkPipelineCache` bytes from `path`, capped at [`MAX_PIPELINE_CACHE_BYTES`],
/// and report whether the file was loaded, missing, or failed to read.
///
/// - If `path` does not exist, returns `(Vec::new(), Missing, None)` silently.
/// - On I/O, directory, allocation, or oversize errors, returns `(Vec::new(), ReadFailed, Some(warn))`
///   with a privacy-safe warning string containing no host paths.
pub(crate) fn load_pipeline_cache_bytes_with_outcome(
    path: &Path,
) -> (Vec<u8>, PipelineCacheLoadOutcome, Option<String>) {
    load_pipeline_cache_bytes_with_cap_and_outcome(path, MAX_PIPELINE_CACHE_BYTES)
}

/// Load serialized `VkPipelineCache` bytes from `path`, capped at [`MAX_PIPELINE_CACHE_BYTES`].
///
/// - If `path` does not exist, returns `Ok(Vec::new())` silently.
/// - On I/O, directory, allocation, or oversize errors, returns a privacy-safe warning string
///   without raw host paths so callers can warn and fall back cleanly to an empty cache.
#[cfg(test)]
pub(crate) fn load_pipeline_cache_bytes(path: &Path) -> std::result::Result<Vec<u8>, String> {
    load_pipeline_cache_bytes_with_cap(path, MAX_PIPELINE_CACHE_BYTES)
}

#[cfg(test)]
pub(super) fn load_pipeline_cache_bytes_with_cap(
    path: &Path,
    max_bytes: usize,
) -> std::result::Result<Vec<u8>, String> {
    let (bytes, _outcome, warn) = load_pipeline_cache_bytes_with_cap_and_outcome(path, max_bytes);
    match warn {
        Some(msg) => Err(msg),
        None => Ok(bytes),
    }
}

fn load_pipeline_cache_bytes_with_cap_and_outcome(
    path: &Path,
    max_bytes: usize,
) -> (Vec<u8>, PipelineCacheLoadOutcome, Option<String>) {
    if path.as_os_str().is_empty() || ends_with_path_separator(path) {
        return (
            Vec::new(),
            PipelineCacheLoadOutcome::ReadFailed,
            Some("pipeline cache path is invalid; starting empty".to_string()),
        );
    }
    let pre_meta = match std::fs::metadata(path) {
        Ok(meta) => meta,
        Err(err) if err.kind() == ErrorKind::NotFound => {
            return (Vec::new(), PipelineCacheLoadOutcome::Missing, None);
        }
        Err(_) => {
            return (
                Vec::new(),
                PipelineCacheLoadOutcome::ReadFailed,
                Some("failed to open pipeline cache; starting empty".to_string()),
            );
        }
    };
    if pre_meta.is_dir() {
        return (
            Vec::new(),
            PipelineCacheLoadOutcome::ReadFailed,
            Some("pipeline cache path is a directory; starting empty".to_string()),
        );
    }
    let max_u64 = max_bytes as u64;
    if pre_meta.len() > max_u64 {
        return (
            Vec::new(),
            PipelineCacheLoadOutcome::ReadFailed,
            Some(oversize_warning(max_bytes)),
        );
    }
    let mut file = match File::open(path) {
        Ok(file) => file,
        Err(err) if err.kind() == ErrorKind::NotFound => {
            return (Vec::new(), PipelineCacheLoadOutcome::Missing, None);
        }
        Err(_) => {
            return (
                Vec::new(),
                PipelineCacheLoadOutcome::ReadFailed,
                Some("failed to open pipeline cache; starting empty".to_string()),
            );
        }
    };
    let meta = match file.metadata() {
        Ok(meta) => meta,
        Err(_) => {
            return (
                Vec::new(),
                PipelineCacheLoadOutcome::ReadFailed,
                Some("failed to stat pipeline cache; starting empty".to_string()),
            );
        }
    };
    if meta.is_dir() {
        return (
            Vec::new(),
            PipelineCacheLoadOutcome::ReadFailed,
            Some("pipeline cache path is a directory; starting empty".to_string()),
        );
    }
    if meta.len() > max_u64 {
        return (
            Vec::new(),
            PipelineCacheLoadOutcome::ReadFailed,
            Some(oversize_warning(max_bytes)),
        );
    }
    let initial_cap = match usize::try_from(meta.len()) {
        Ok(cap) if cap <= max_bytes => cap,
        _ => {
            return (
                Vec::new(),
                PipelineCacheLoadOutcome::ReadFailed,
                Some(oversize_warning(max_bytes)),
            );
        }
    };
    match read_pipeline_cache_bounded(
        &mut file,
        initial_cap,
        max_bytes,
        READ_CHUNK_BYTES,
        |buf, additional| buf.try_reserve_exact(additional).is_ok(),
        |buf, additional| buf.try_reserve_exact(additional).is_ok(),
    ) {
        Ok(bytes) => (bytes, PipelineCacheLoadOutcome::Loaded, None),
        Err(warn) => (Vec::new(), PipelineCacheLoadOutcome::ReadFailed, Some(warn)),
    }
}

fn read_pipeline_cache_bounded<R, ReserveExact, Reserve>(
    reader: &mut R,
    initial_cap: usize,
    max_bytes: usize,
    chunk_bytes: usize,
    mut reserve_exact: ReserveExact,
    mut reserve: Reserve,
) -> std::result::Result<Vec<u8>, String>
where
    R: std::io::Read,
    ReserveExact: FnMut(&mut Vec<u8>, usize) -> bool,
    Reserve: FnMut(&mut Vec<u8>, usize) -> bool,
{
    let clamped_initial_cap = initial_cap.min(max_bytes);
    let mut bytes = Vec::new();
    if clamped_initial_cap > 0 && !reserve_exact(&mut bytes, clamped_initial_cap) {
        return Err(OOM_LOAD_WARNING.to_string());
    }

    let max_chunk = chunk_bytes.max(1).min(max_bytes.saturating_add(1));
    let initial_chunk_len = initial_cap.saturating_add(1).min(max_chunk).max(1);
    let mut chunk = Vec::new();
    if chunk.try_reserve_exact(initial_chunk_len).is_err() {
        return Err(OOM_LOAD_WARNING.to_string());
    }
    chunk.resize(initial_chunk_len, 0);

    loop {
        let remaining_plus_one = max_bytes
            .checked_sub(bytes.len())
            .map(|remaining| remaining.saturating_add(1))
            .unwrap_or(0);
        if remaining_plus_one == 0 {
            return Err(oversize_warning(max_bytes));
        }
        let to_read = chunk.len().min(remaining_plus_one);
        let n = match reader.read(&mut chunk[..to_read]) {
            Ok(0) => return Ok(bytes),
            Ok(n) => n,
            Err(err) if err.kind() == ErrorKind::Interrupted => continue,
            Err(_) => return Err("failed to read pipeline cache; starting empty".to_string()),
        };
        let new_len = match bytes.len().checked_add(n) {
            Some(len) if len <= max_bytes => len,
            _ => return Err(oversize_warning(max_bytes)),
        };
        if bytes.capacity() - bytes.len() < n {
            // Avoid unbounded geometric doubling near `max_bytes`: try a bounded growth step
            // capped at `max_bytes - bytes.len()`, falling back to `n` exact.
            let remaining = max_bytes - bytes.len();
            let capped_grow = bytes.len().max(n).min(remaining);
            if !reserve(&mut bytes, capped_grow) && (capped_grow == n || !reserve(&mut bytes, n)) {
                return Err(OOM_LOAD_WARNING.to_string());
            }
        }
        bytes.extend_from_slice(&chunk[..n]);
        debug_assert_eq!(bytes.len(), new_len);
        if n == to_read && chunk.len() < max_chunk {
            let grown_len = chunk.len().saturating_mul(2).min(max_chunk);
            let extra = grown_len - chunk.len();
            if chunk.try_reserve_exact(extra).is_ok() {
                chunk.resize(grown_len, 0);
            }
        }
    }
}

fn cap_limit_label(max_bytes: usize) -> String {
    const GIB: usize = 1024 * 1024 * 1024;
    if max_bytes > 0 && max_bytes % GIB == 0 {
        format!("{} GiB", max_bytes / GIB)
    } else {
        format!("{max_bytes}-byte")
    }
}

fn oversize_warning(max_bytes: usize) -> String {
    format!(
        "pipeline cache exceeds {} limit; starting empty",
        cap_limit_label(max_bytes)
    )
}

pub(super) fn oversize_save_warning(max_bytes: usize) -> String {
    format!(
        "pipeline cache exceeds {} limit; skipping save",
        cap_limit_label(max_bytes)
    )
}

/// Atomically persist serialized `VkPipelineCache` bytes to `path`, capped at
/// [`MAX_PIPELINE_CACHE_BYTES`].
///
/// Empty slices are a no-op so an empty cache never clobbers an existing valid cache file.
/// Slices exceeding [`MAX_PIPELINE_CACHE_BYTES`] return an error without writing or creating
/// temp files so an existing valid cache file is never clobbered.
/// Writes to a unique same-directory temp file (`create_new`), syncs to disk, and renames it
/// over `path`, removing the temp file best-effort on failure.
pub(crate) fn save_pipeline_cache_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    save_pipeline_cache_atomic_with_cap(path, bytes, MAX_PIPELINE_CACHE_BYTES)
}

pub(super) fn save_pipeline_cache_atomic_with_cap(
    path: &Path,
    bytes: &[u8],
    max_bytes: usize,
) -> Result<()> {
    if bytes.is_empty() {
        return Ok(());
    }
    if bytes.len() > max_bytes {
        anyhow::bail!("{}", oversize_save_warning(max_bytes));
    }
    if path.as_os_str().is_empty()
        || ends_with_path_separator(path)
        || path.file_name().is_none_or(|name| name.is_empty())
    {
        anyhow::bail!("pipeline cache path must name a file");
    }
    if matches!(std::fs::metadata(path), Ok(meta) if meta.is_dir()) {
        anyhow::bail!("pipeline cache path is a directory");
    }
    write_bytes_atomic(path, bytes, "--pipeline-cache", true)
}

/// Resolve the default GUI pipeline cache path.
///
/// `NYXIA_PIPELINE_CACHE` takes precedence when set:
/// - Empty/whitespace, `"off"`, `"0"`, or `"none"` (ASCII case-insensitive) disables caching.
/// - Any other value is used directly as the cache file path.
///
/// When unset, uses the platform user cache directory without adding extra dependencies:
/// - Windows: `%LOCALAPPDATA%/nyxia/vk_pipeline_cache.bin`
/// - macOS: `$HOME/Library/Caches/nyxia/vk_pipeline_cache.bin`
/// - Other Unix: `$XDG_CACHE_HOME/nyxia/vk_pipeline_cache.bin` or
///   `$HOME/.cache/nyxia/vk_pipeline_cache.bin`
pub(crate) fn default_gui_pipeline_cache_path() -> Option<PathBuf> {
    resolve_gui_pipeline_cache_path(
        std::env::var_os(PIPELINE_CACHE_ENV),
        std::env::var_os("LOCALAPPDATA"),
        std::env::var_os("XDG_CACHE_HOME"),
        std::env::var_os("HOME"),
    )
}

fn resolve_gui_pipeline_cache_path(
    env_override: Option<OsString>,
    local_app_data: Option<OsString>,
    xdg_cache_home: Option<OsString>,
    home: Option<OsString>,
) -> Option<PathBuf> {
    if let Some(raw) = env_override {
        return parse_env_override(raw);
    }
    default_platform_cache_path(local_app_data, xdg_cache_home, home)
}

fn parse_env_override(raw: OsString) -> Option<PathBuf> {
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
fn default_platform_cache_path(
    local_app_data: Option<OsString>,
    _xdg_cache_home: Option<OsString>,
    _home: Option<OsString>,
) -> Option<PathBuf> {
    let base = local_app_data.filter(|v| !v.is_empty())?;
    Some(PathBuf::from(base).join(CACHE_SUBDIR).join(CACHE_FILE_NAME))
}

#[cfg(target_os = "macos")]
fn default_platform_cache_path(
    _local_app_data: Option<OsString>,
    _xdg_cache_home: Option<OsString>,
    home: Option<OsString>,
) -> Option<PathBuf> {
    let base = home.filter(|v| !v.is_empty())?;
    Some(
        PathBuf::from(base)
            .join("Library")
            .join("Caches")
            .join(CACHE_SUBDIR)
            .join(CACHE_FILE_NAME),
    )
}

#[cfg(all(not(target_os = "windows"), not(target_os = "macos")))]
fn default_platform_cache_path(
    _local_app_data: Option<OsString>,
    xdg_cache_home: Option<OsString>,
    home: Option<OsString>,
) -> Option<PathBuf> {
    if let Some(base) = xdg_cache_home.filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(base).join(CACHE_SUBDIR).join(CACHE_FILE_NAME));
    }
    let base = home.filter(|v| !v.is_empty())?;
    Some(
        PathBuf::from(base)
            .join(".cache")
            .join(CACHE_SUBDIR)
            .join(CACHE_FILE_NAME),
    )
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    fn unique_temp_dir(label: &str) -> PathBuf {
        static NEXT_ID: AtomicUsize = AtomicUsize::new(0);
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "nyxia-pipeline-cache-{label}-{}-{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn pipeline_cache_cap_is_eight_gib() {
        #[cfg(target_pointer_width = "64")]
        {
            assert_eq!(MAX_PIPELINE_CACHE_BYTES, 8 * 1024 * 1024 * 1024);
            assert_eq!(
                oversize_warning(MAX_PIPELINE_CACHE_BYTES),
                "pipeline cache exceeds 8 GiB limit; starting empty"
            );
            assert_eq!(
                oversize_save_warning(MAX_PIPELINE_CACHE_BYTES),
                "pipeline cache exceeds 8 GiB limit; skipping save"
            );
        }
        #[cfg(not(target_pointer_width = "64"))]
        {
            assert_eq!(MAX_PIPELINE_CACHE_BYTES, usize::MAX);
        }
    }

    #[test]
    fn save_rejects_oversize_bytes_without_clobbering_or_temp_leftovers() {
        let dir = unique_temp_dir("save-oversize");
        let path = dir.join("vk_cache.bin");

        // Rejecting oversize bytes when no file exists must leave the directory empty.
        let err_missing = save_pipeline_cache_atomic_with_cap(&path, &[0xABu8; 65], 64)
            .unwrap_err()
            .to_string();
        assert!(err_missing.contains("exceeds"), "{err_missing}");
        assert!(err_missing.contains("skipping save"), "{err_missing}");
        assert!(
            !err_missing.contains(&dir.to_string_lossy().to_string()),
            "{err_missing}"
        );
        assert!(!path.exists());
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 0);

        // Existing valid cache file must be preserved byte-for-byte with no temp leftovers.
        save_pipeline_cache_atomic_with_cap(&path, b"keep-me", 64).unwrap();
        let err_existing = save_pipeline_cache_atomic_with_cap(&path, &[0xCDu8; 65], 64)
            .unwrap_err()
            .to_string();
        assert!(err_existing.contains("exceeds"), "{err_existing}");
        assert!(err_existing.contains("skipping save"), "{err_existing}");
        assert!(
            !err_existing.contains(&dir.to_string_lossy().to_string()),
            "{err_existing}"
        );
        assert_eq!(
            load_pipeline_cache_bytes_with_cap(&path, 64),
            Ok(b"keep-me".to_vec())
        );
        let entries: Vec<_> = fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(entries, vec!["vk_cache.bin"]);

        // Exact cap succeeds.
        save_pipeline_cache_atomic_with_cap(&path, &[0xEFu8; 64], 64).unwrap();
        assert_eq!(
            load_pipeline_cache_bytes_with_cap(&path, 64),
            Ok(vec![0xEFu8; 64])
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn load_missing_file_returns_empty_silently() {
        let dir = unique_temp_dir("missing");
        let path = dir.join("does_not_exist.bin");
        assert_eq!(load_pipeline_cache_bytes(&path), Ok(Vec::new()));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn save_and_reload_round_trip_creates_parents() {
        let dir = unique_temp_dir("roundtrip");
        let path = dir.join("nested").join("cache").join("vk_cache.bin");
        let payload = b"nyxia-fake-pipeline-cache-v1".to_vec();

        save_pipeline_cache_atomic(&path, &payload).unwrap();
        assert_eq!(load_pipeline_cache_bytes(&path), Ok(payload));

        let entries: Vec<_> = fs::read_dir(path.parent().unwrap())
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(entries, vec!["vk_cache.bin"]);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn atomic_overwrite_replaces_existing_file_without_temp_leftovers() {
        let dir = unique_temp_dir("overwrite");
        let path = dir.join("vk_cache.bin");

        save_pipeline_cache_atomic(&path, b"first-payload").unwrap();
        save_pipeline_cache_atomic(&path, b"second-longer-payload").unwrap();

        assert_eq!(
            load_pipeline_cache_bytes(&path),
            Ok(b"second-longer-payload".to_vec())
        );

        save_pipeline_cache_atomic(&path, b"short").unwrap();
        assert_eq!(load_pipeline_cache_bytes(&path), Ok(b"short".to_vec()));

        let entries: Vec<_> = fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(entries, vec!["vk_cache.bin"]);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn save_rejects_directory_and_invalid_paths_without_temp_leftovers() {
        let dir = unique_temp_dir("save-invalid-paths");
        let existing = dir.join("vk_cache.bin");
        save_pipeline_cache_atomic(&existing, b"keep-existing").unwrap();

        for bad in ["", "nested/", "nested\\", ".", "..", "/"] {
            let err = save_pipeline_cache_atomic(Path::new(bad), b"payload")
                .unwrap_err()
                .to_string();
            assert!(err.contains("must name a file"), "for {bad:?}: {err}");
        }

        let dir_err = save_pipeline_cache_atomic(&dir, b"payload")
            .unwrap_err()
            .to_string();
        assert!(dir_err.contains("directory"), "{dir_err}");
        assert!(
            !dir_err.contains(&dir.to_string_lossy().to_string()),
            "{dir_err}"
        );

        let parent_dir = dir.parent().unwrap();
        let dir_name = dir.file_name().unwrap().to_string_lossy();
        let temp_prefix = format!(".{dir_name}.tmp-");
        assert!(fs::read_dir(parent_dir).unwrap().all(|e| {
            !e.unwrap()
                .file_name()
                .to_string_lossy()
                .starts_with(&temp_prefix)
        }));
        assert_eq!(
            load_pipeline_cache_bytes(&existing),
            Ok(b"keep-existing".to_vec())
        );
        let entries: Vec<_> = fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(entries, vec!["vk_cache.bin"]);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn load_multi_chunk_exact_growth_truncation_and_oversize() {
        let payload: Vec<u8> = (0u8..19).collect();

        // Exact cap across multiple small chunks (chunk_bytes = 7).
        let exact = read_pipeline_cache_bounded(
            &mut std::io::Cursor::new(&payload),
            payload.len(),
            payload.len(),
            7,
            |buf, additional| buf.try_reserve_exact(additional).is_ok(),
            |buf, additional| buf.try_reserve_exact(additional).is_ok(),
        );
        assert_eq!(exact, Ok(payload.clone()));

        // Concurrent growth past initial stat length, still within max_bytes.
        let mut max_growth_request = 0usize;
        let grown = read_pipeline_cache_bounded(
            &mut std::io::Cursor::new(&payload),
            5,
            payload.len(),
            7,
            |buf, additional| buf.try_reserve_exact(additional).is_ok(),
            |buf, additional| {
                max_growth_request = max_growth_request.max(additional);
                assert!(buf.len() + additional <= payload.len());
                buf.try_reserve_exact(additional).is_ok()
            },
        );
        assert_eq!(grown, Ok(payload.clone()));
        assert!(max_growth_request > 0);

        // Empty at stat, grew concurrently up to exact cap.
        let grown_from_zero = read_pipeline_cache_bounded(
            &mut std::io::Cursor::new(&payload),
            0,
            payload.len(),
            7,
            |buf, additional| buf.try_reserve_exact(additional).is_ok(),
            |buf, additional| {
                assert!(buf.len() + additional <= payload.len());
                buf.try_reserve_exact(additional).is_ok()
            },
        );
        assert_eq!(grown_from_zero, Ok(payload.clone()));

        // Concurrent truncation after stat succeeds with actual bytes.
        let truncated = read_pipeline_cache_bounded(
            &mut std::io::Cursor::new(&payload),
            32,
            32,
            7,
            |buf, additional| buf.try_reserve_exact(additional).is_ok(),
            |buf, additional| buf.try_reserve_exact(additional).is_ok(),
        );
        assert_eq!(truncated, Ok(payload.clone()));

        // Concurrent growth past max_bytes (cap + 1) rejects with oversize warning.
        let oversize = read_pipeline_cache_bounded(
            &mut std::io::Cursor::new(&payload),
            18,
            18,
            7,
            |buf, additional| buf.try_reserve_exact(additional).is_ok(),
            |buf, additional| buf.try_reserve_exact(additional).is_ok(),
        );
        assert_eq!(oversize, Err(oversize_warning(18)));
    }

    #[test]
    fn load_multi_mib_file_round_trip() {
        let dir = unique_temp_dir("multi-mib");
        let path = dir.join("vk_cache.bin");
        let len = READ_CHUNK_BYTES * 2 + 137;
        let payload: Vec<u8> = (0..len).map(|i| (i % 251) as u8).collect();
        save_pipeline_cache_atomic_with_cap(&path, &payload, len).unwrap();

        assert_eq!(load_pipeline_cache_bytes_with_cap(&path, len), Ok(payload));
        assert_eq!(
            load_pipeline_cache_bytes_with_cap(&path, len - 1),
            Err(oversize_warning(len - 1))
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn load_fallible_reserve_failure_returns_privacy_safe_error() {
        let payload = vec![0x5Au8; 32];

        // Failure during initial pre-allocation.
        let initial_oom = read_pipeline_cache_bounded(
            &mut std::io::Cursor::new(&payload),
            payload.len(),
            payload.len(),
            8,
            |_buf, _additional| false,
            |buf, additional| buf.try_reserve_exact(additional).is_ok(),
        );
        assert_eq!(
            initial_oom,
            Err("insufficient memory to load pipeline cache; starting empty".to_string())
        );

        // Failure during concurrent-growth reserve.
        let growth_oom = read_pipeline_cache_bounded(
            &mut std::io::Cursor::new(&payload),
            4,
            payload.len(),
            8,
            |buf, additional| buf.try_reserve_exact(additional).is_ok(),
            |_buf, _additional| false,
        );
        assert_eq!(
            growth_oom,
            Err("insufficient memory to load pipeline cache; starting empty".to_string())
        );
    }

    #[test]
    fn load_handles_interrupted_and_read_errors() {
        struct FlakyReader {
            data: Vec<u8>,
            pos: usize,
            interrupted_once: bool,
            fail_after_interrupt: bool,
        }

        impl std::io::Read for FlakyReader {
            fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
                if !self.interrupted_once {
                    self.interrupted_once = true;
                    return Err(std::io::Error::from(ErrorKind::Interrupted));
                }
                if self.fail_after_interrupt {
                    return Err(std::io::Error::from(ErrorKind::Other));
                }
                let remaining = &self.data[self.pos..];
                let n = remaining.len().min(buf.len());
                buf[..n].copy_from_slice(&remaining[..n]);
                self.pos += n;
                Ok(n)
            }
        }

        let ok_res = read_pipeline_cache_bounded(
            &mut FlakyReader {
                data: b"retry-ok".to_vec(),
                pos: 0,
                interrupted_once: false,
                fail_after_interrupt: false,
            },
            8,
            8,
            4,
            |buf, additional| buf.try_reserve_exact(additional).is_ok(),
            |buf, additional| buf.try_reserve_exact(additional).is_ok(),
        );
        assert_eq!(ok_res, Ok(b"retry-ok".to_vec()));

        let err_res = read_pipeline_cache_bounded(
            &mut FlakyReader {
                data: b"boom".to_vec(),
                pos: 0,
                interrupted_once: false,
                fail_after_interrupt: true,
            },
            4,
            4,
            4,
            |buf, additional| buf.try_reserve_exact(additional).is_ok(),
            |buf, additional| buf.try_reserve_exact(additional).is_ok(),
        );
        assert_eq!(
            err_res,
            Err("failed to read pipeline cache; starting empty".to_string())
        );
    }

    #[test]
    fn save_empty_bytes_does_not_clobber_existing_cache() {
        let dir = unique_temp_dir("empty");
        let path = dir.join("vk_cache.bin");

        save_pipeline_cache_atomic(&path, b"keep-me").unwrap();
        save_pipeline_cache_atomic(&path, &[]).unwrap();

        assert_eq!(load_pipeline_cache_bytes(&path), Ok(b"keep-me".to_vec()));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn load_rejects_oversize_file_without_leaking_path() {
        let dir = unique_temp_dir("oversize");
        let path = dir.join("huge.bin");
        fs::write(&path, vec![0xABu8; 65]).unwrap();

        let err = load_pipeline_cache_bytes_with_cap(&path, 64).unwrap_err();
        assert!(err.contains("exceeds"), "{err}");
        assert!(!err.contains(&dir.to_string_lossy().to_string()), "{err}");

        // Exact cap succeeds.
        assert_eq!(
            load_pipeline_cache_bytes_with_cap(&path, 65).unwrap().len(),
            65
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn load_directory_returns_privacy_safe_error() {
        let dir = unique_temp_dir("dir");
        let err = load_pipeline_cache_bytes(&dir).unwrap_err();
        assert!(err.contains("directory"), "{err}");
        assert!(!err.contains(&dir.to_string_lossy().to_string()), "{err}");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn resolve_env_override_handles_disable_and_explicit_paths() {
        for disabled in ["", "   ", "off", "OFF", "0", "none", "None"] {
            assert_eq!(
                resolve_gui_pipeline_cache_path(
                    Some(OsString::from(disabled)),
                    Some(OsString::from("C:\\AppData\\Local")),
                    Some(OsString::from("/tmp/xdg")),
                    Some(OsString::from("/tmp/sample-base")),
                ),
                None,
                "disabled={disabled:?}"
            );
        }

        let explicit = PathBuf::from("custom/pipeline.bin");
        assert_eq!(
            resolve_gui_pipeline_cache_path(
                Some(OsString::from("  custom/pipeline.bin  ")),
                None,
                None,
                None,
            ),
            Some(explicit)
        );
    }

    #[test]
    fn default_platform_cache_path_uses_expected_base_dir() {
        #[cfg(target_os = "windows")]
        {
            assert_eq!(
                default_platform_cache_path(Some(OsString::from("C:\\CacheRoot")), None, None),
                Some(
                    PathBuf::from("C:\\CacheRoot")
                        .join("nyxia")
                        .join("vk_pipeline_cache.bin")
                )
            );
            assert_eq!(default_platform_cache_path(None, None, None), None);
        }
        #[cfg(target_os = "macos")]
        {
            assert_eq!(
                default_platform_cache_path(None, None, Some(OsString::from("/tmp/sample-base"))),
                Some(PathBuf::from(
                    "/tmp/sample-base/Library/Caches/nyxia/vk_pipeline_cache.bin"
                ))
            );
            assert_eq!(default_platform_cache_path(None, None, None), None);
        }
        #[cfg(all(not(target_os = "windows"), not(target_os = "macos")))]
        {
            assert_eq!(
                default_platform_cache_path(
                    None,
                    Some(OsString::from("/xdg/cache")),
                    Some(OsString::from("/tmp/sample-base")),
                ),
                Some(PathBuf::from("/xdg/cache/nyxia/vk_pipeline_cache.bin"))
            );
            assert_eq!(
                default_platform_cache_path(None, None, Some(OsString::from("/tmp/sample-base"))),
                Some(PathBuf::from(
                    "/tmp/sample-base/.cache/nyxia/vk_pipeline_cache.bin"
                ))
            );
            assert_eq!(default_platform_cache_path(None, None, None), None);
        }
    }

    #[test]
    fn load_outcome_distinguishes_missing_loaded_empty_and_read_failed() {
        let dir = unique_temp_dir("load-outcome");
        let missing = dir.join("never_created_cache.bin");
        let (bytes, outcome, warn) = load_pipeline_cache_bytes_with_outcome(&missing);
        assert!(bytes.is_empty());
        assert_eq!(outcome, PipelineCacheLoadOutcome::Missing);
        assert_eq!(outcome.as_str(), "missing");
        assert!(warn.is_none());

        // Existing 0-byte file reports Loaded (not Missing).
        let empty = dir.join("empty_cache.bin");
        fs::write(&empty, b"").unwrap();
        let (bytes, outcome, warn) = load_pipeline_cache_bytes_with_outcome(&empty);
        assert!(bytes.is_empty());
        assert_eq!(outcome, PipelineCacheLoadOutcome::Loaded);
        assert_eq!(outcome.as_str(), "loaded");
        assert!(warn.is_none());

        // Existing non-empty file reports Loaded with bytes.
        let populated = dir.join("warm_cache.bin");
        fs::write(&populated, b"cached-blob").unwrap();
        let (bytes, outcome, warn) = load_pipeline_cache_bytes_with_outcome(&populated);
        assert_eq!(bytes, b"cached-blob");
        assert_eq!(outcome, PipelineCacheLoadOutcome::Loaded);
        assert!(warn.is_none());

        // Directory path reports ReadFailed with a privacy-safe warning (no path leaked).
        let (bytes, outcome, warn) = load_pipeline_cache_bytes_with_outcome(&dir);
        assert!(bytes.is_empty());
        assert_eq!(outcome, PipelineCacheLoadOutcome::ReadFailed);
        assert_eq!(outcome.as_str(), "read_failed");
        let warn = warn.expect("warning for directory path");
        assert!(!warn.contains(&dir.to_string_lossy().to_string()), "{warn}");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn maps_every_init_status_and_reject_reason_and_formats_privacy_safe_line() {
        let dir = unique_temp_dir("diag-privacy");
        let secret_marker = "private_cache_filename_marker_must_not_appear";
        let secret_path = dir.join(format!("{secret_marker}.bin"));
        fs::write(&secret_path, b"synthetic-bytes").unwrap();
        let (_bytes, loaded_outcome, _warn) = load_pipeline_cache_bytes_with_outcome(&secret_path);
        assert_eq!(loaded_outcome, PipelineCacheLoadOutcome::Loaded);

        // NotSupplied
        let not_supplied = PipelineCacheSummary::from_init_status(
            PipelineCacheInitStatus::NotSupplied,
            PipelineCacheLoadOutcome::Missing,
        );
        assert_eq!(not_supplied.status, "not_supplied");
        assert_eq!(not_supplied.load_outcome, "missing");
        assert_eq!(not_supplied.supplied_bytes, 0);
        assert_eq!(not_supplied.post_init_bytes, None);
        assert_eq!(not_supplied.empty_baseline_bytes, None);
        assert_eq!(not_supplied.driver_retained_data, None);
        assert!(!not_supplied.replaced_with_empty);
        assert_eq!(not_supplied.reject_reason, None);
        assert_eq!(not_supplied.vk_result, None);
        let line = format_pipeline_cache_init_diagnostic(&not_supplied);
        assert_eq!(
            line,
            "[nyxia-app] pipeline_cache init status=not_supplied supplied_bytes=0 post_init_bytes=none empty_baseline_bytes=none driver_retained_data=none replaced_with_empty=false load_outcome=missing"
        );

        // EmptySupplied (with ReadFailed vs Missing vs Loaded distinction)
        for (load_outcome, load_str) in [
            (PipelineCacheLoadOutcome::Missing, "missing"),
            (PipelineCacheLoadOutcome::Loaded, "loaded"),
            (PipelineCacheLoadOutcome::ReadFailed, "read_failed"),
        ] {
            let empty_supplied = PipelineCacheSummary::from_init_status(
                PipelineCacheInitStatus::EmptySupplied,
                load_outcome,
            );
            assert_eq!(empty_supplied.status, "empty_supplied");
            assert_eq!(empty_supplied.load_outcome, load_str);
            assert_eq!(empty_supplied.supplied_bytes, 0);
            assert!(!empty_supplied.replaced_with_empty);
            assert_eq!(empty_supplied.driver_retained_data, None);
            assert_eq!(
                format_pipeline_cache_init_diagnostic(&empty_supplied),
                format!(
                    "[nyxia-app] pipeline_cache init status=empty_supplied supplied_bytes=0 post_init_bytes=none empty_baseline_bytes=none driver_retained_data=none replaced_with_empty=false load_outcome={load_str}"
                )
            );
        }

        // Accepted warm cache (post_init_bytes > empty_baseline_bytes)
        let warm = PipelineCacheSummary::from_init_status(
            PipelineCacheInitStatus::Accepted {
                supplied_bytes: 4096,
                post_init_bytes: Some(4096),
                empty_baseline_bytes: Some(52),
            },
            loaded_outcome,
        );
        assert_eq!(warm.status, "accepted");
        assert_eq!(warm.supplied_bytes, 4096);
        assert_eq!(warm.post_init_bytes, Some(4096));
        assert_eq!(warm.empty_baseline_bytes, Some(52));
        assert_eq!(warm.driver_retained_data, Some(true));
        assert!(!warm.replaced_with_empty);
        assert_eq!(warm.reject_reason, None);
        assert_eq!(warm.vk_result, None);
        let warm_diag = format_pipeline_cache_init_diagnostic(&warm);
        assert_eq!(
            warm_diag,
            "[nyxia-app] pipeline_cache init status=accepted supplied_bytes=4096 post_init_bytes=4096 empty_baseline_bytes=52 driver_retained_data=true replaced_with_empty=false load_outcome=loaded"
        );
        assert!(!warm_diag.contains(secret_marker));
        assert!(!warm_diag.contains(&dir.to_string_lossy().to_string()));

        // Accepted but silently emptied to driver's 52-byte baseline (trailing metadata beyond 32B header)
        let silently_emptied = PipelineCacheSummary::from_init_status(
            PipelineCacheInitStatus::Accepted {
                supplied_bytes: 8192,
                post_init_bytes: Some(52),
                empty_baseline_bytes: Some(52),
            },
            loaded_outcome,
        );
        assert_eq!(silently_emptied.status, "accepted");
        assert_eq!(silently_emptied.post_init_bytes, Some(52));
        assert_eq!(silently_emptied.empty_baseline_bytes, Some(52));
        assert_eq!(silently_emptied.driver_retained_data, Some(false));
        assert!(!silently_emptied.replaced_with_empty);
        assert_eq!(
            format_pipeline_cache_init_diagnostic(&silently_emptied),
            "[nyxia-app] pipeline_cache init status=accepted supplied_bytes=8192 post_init_bytes=52 empty_baseline_bytes=52 driver_retained_data=false replaced_with_empty=false load_outcome=loaded"
        );

        // Accepted when size probe failed
        let probe_failed = PipelineCacheSummary::from_init_status(
            PipelineCacheInitStatus::Accepted {
                supplied_bytes: 1024,
                post_init_bytes: None,
                empty_baseline_bytes: None,
            },
            loaded_outcome,
        );
        assert_eq!(probe_failed.driver_retained_data, None);
        assert_eq!(
            format_pipeline_cache_init_diagnostic(&probe_failed),
            "[nyxia-app] pipeline_cache init status=accepted supplied_bytes=1024 post_init_bytes=none empty_baseline_bytes=none driver_retained_data=none replaced_with_empty=false load_outcome=loaded"
        );

        // HeaderRejectedFallback for every PipelineCacheRejectReason variant
        for (reason, expected_token) in [
            (PipelineCacheRejectReason::TooShort, "too_short"),
            (
                PipelineCacheRejectReason::InvalidHeaderSize,
                "invalid_header_size",
            ),
            (
                PipelineCacheRejectReason::InvalidHeaderVersion,
                "invalid_header_version",
            ),
            (PipelineCacheRejectReason::VendorMismatch, "vendor_mismatch"),
            (PipelineCacheRejectReason::DeviceMismatch, "device_mismatch"),
            (PipelineCacheRejectReason::UuidMismatch, "uuid_mismatch"),
        ] {
            let rejected = PipelineCacheSummary::from_init_status(
                PipelineCacheInitStatus::HeaderRejectedFallback {
                    supplied_bytes: 128,
                    reason,
                    post_init_bytes: Some(52),
                },
                loaded_outcome,
            );
            assert_eq!(rejected.status, "header_rejected_fallback");
            assert_eq!(rejected.supplied_bytes, 128);
            assert_eq!(rejected.post_init_bytes, Some(52));
            assert_eq!(rejected.empty_baseline_bytes, None);
            assert_eq!(rejected.driver_retained_data, None);
            assert!(rejected.replaced_with_empty);
            assert_eq!(rejected.reject_reason.as_deref(), Some(expected_token));
            assert_eq!(rejected.vk_result, None);
            let diag = format_pipeline_cache_init_diagnostic(&rejected);
            assert_eq!(
                diag,
                format!(
                    "[nyxia-app] pipeline_cache init status=header_rejected_fallback supplied_bytes=128 post_init_bytes=52 empty_baseline_bytes=none driver_retained_data=none replaced_with_empty=true reject_reason={expected_token} load_outcome=loaded"
                )
            );
            assert!(!diag.contains(secret_marker));
        }

        // DriverRejectedFallback
        let driver_rejected = PipelineCacheSummary::from_init_status(
            PipelineCacheInitStatus::DriverRejectedFallback {
                supplied_bytes: 2048,
                vk_result: -3,
                post_init_bytes: Some(52),
            },
            loaded_outcome,
        );
        assert_eq!(driver_rejected.status, "driver_rejected_fallback");
        assert_eq!(driver_rejected.supplied_bytes, 2048);
        assert_eq!(driver_rejected.post_init_bytes, Some(52));
        assert_eq!(driver_rejected.empty_baseline_bytes, None);
        assert_eq!(driver_rejected.driver_retained_data, None);
        assert!(driver_rejected.replaced_with_empty);
        assert_eq!(driver_rejected.reject_reason, None);
        assert_eq!(driver_rejected.vk_result, Some(-3));
        assert_eq!(
            format_pipeline_cache_init_diagnostic(&driver_rejected),
            "[nyxia-app] pipeline_cache init status=driver_rejected_fallback supplied_bytes=2048 post_init_bytes=52 empty_baseline_bytes=none driver_retained_data=none replaced_with_empty=true vk_result=-3 load_outcome=loaded"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn amd_exe_basename_warning_enforces_exact_lowercase_and_privacy() {
        // Exact canonical lowercase basename on AMD with non-empty cache -> silent.
        assert_eq!(
            amd_exe_basename_pipeline_cache_warning(
                AMD_PCI_VENDOR_ID,
                4096,
                Some(OsStr::new("nyxia-app.exe")),
            ),
            None
        );

        // Uppercase, mixed-case, and tag-suffixed basenames on AMD with non-empty cache -> warn
        // with fixed string (never echoing the actual basename).
        for bad_name in [
            "NYXIA-APP.EXE",
            "Nyxia-App.exe",
            "nyxia-app-deadbeef.exe",
            "custom-secret-runner.exe",
        ] {
            let warn = amd_exe_basename_pipeline_cache_warning(
                AMD_PCI_VENDOR_ID,
                4096,
                Some(OsStr::new(bad_name)),
            )
            .unwrap_or_else(|| panic!("expected warning for {bad_name}"));
            assert!(warn.contains("nyxia-app.exe"), "{warn}");
            assert!(warn.contains("builds/<tag>/nyxia-app.exe"), "{warn}");
            assert!(
                !warn.contains(bad_name),
                "warning must never echo actual basename {bad_name:?}: {warn}"
            );
        }

        // Non-AMD vendors (NVIDIA, Intel) -> silent even with renamed executable.
        for vendor_id in [0x10DE, 0x8086] {
            assert_eq!(
                amd_exe_basename_pipeline_cache_warning(
                    vendor_id,
                    4096,
                    Some(OsStr::new("nyxia-app-deadbeef.exe")),
                ),
                None,
                "vendor_id=0x{vendor_id:04X}"
            );
        }

        // Empty or missing supplied cache -> silent even on AMD with renamed executable.
        assert_eq!(
            amd_exe_basename_pipeline_cache_warning(
                AMD_PCI_VENDOR_ID,
                0,
                Some(OsStr::new("nyxia-app-deadbeef.exe")),
            ),
            None
        );
        assert_eq!(
            amd_exe_basename_pipeline_cache_warning(AMD_PCI_VENDOR_ID, 0, None),
            None
        );

        // Missing basename (`None`) on AMD with non-empty cache -> warn safely.
        assert_eq!(
            amd_exe_basename_pipeline_cache_warning(AMD_PCI_VENDOR_ID, 1, None),
            Some(AMD_NON_CANONICAL_EXE_BASENAME_WARNING)
        );

        // Non-UTF-8 basename via OsStr on AMD with non-empty cache -> warn safely without panic.
        #[cfg(unix)]
        let non_utf8: OsString = {
            use std::os::unix::ffi::OsStrExt;
            OsStr::from_bytes(&[0x6E, 0x79, 0xFF, 0xFE]).to_os_string()
        };
        #[cfg(windows)]
        let non_utf8: OsString = {
            use std::os::windows::ffi::OsStringExt;
            OsString::from_wide(&[0x006E, 0x0079, 0xD800])
        };
        assert_eq!(
            amd_exe_basename_pipeline_cache_warning(
                AMD_PCI_VENDOR_ID,
                4096,
                Some(non_utf8.as_os_str()),
            ),
            Some(AMD_NON_CANONICAL_EXE_BASENAME_WARNING)
        );
    }

    #[test]
    fn pipeline_cache_zero_hit_warning_enforces_retained_and_threshold() {
        // Below graphics threshold (19 < 20) -> silent.
        let below = VkPipelineFeedbackSummary {
            feedback_valid_graphics: 19,
            feedback_cache_hit_graphics: 0,
            ..VkPipelineFeedbackSummary::default()
        };
        assert_eq!(
            format_pipeline_cache_zero_hit_warning(Some(true), &below),
            None
        );

        // Exact threshold (20 >= 20) with 0 graphics hits and retained data -> warn as *possible*.
        let at_threshold = VkPipelineFeedbackSummary {
            feedback_valid_graphics: 20,
            feedback_cache_hit_graphics: 0,
            feedback_valid_mesh: 50,
            feedback_cache_hit_mesh: 12,
            feedback_valid_compute: 100,
            feedback_cache_hit_compute: 3,
            ..VkPipelineFeedbackSummary::default()
        };
        let warn = format_pipeline_cache_zero_hit_warning(Some(true), &at_threshold)
            .expect("expected warning at 20 valid graphics with 0 hits");
        assert!(warn.contains("possible"), "{warn}");
        assert!(warn.contains("driver_retained_data=true"), "{warn}");
        assert!(warn.contains("feedback_valid_graphics=20"), "{warn}");
        assert!(warn.contains("feedback_cache_hit_graphics=0"), "{warn}");
        assert!(warn.contains("nyxia-app.exe"), "{warn}");

        // Any graphics cache hit (> 0) -> silent.
        let with_hit = VkPipelineFeedbackSummary {
            feedback_valid_graphics: 20,
            feedback_cache_hit_graphics: 1,
            ..VkPipelineFeedbackSummary::default()
        };
        assert_eq!(
            format_pipeline_cache_zero_hit_warning(Some(true), &with_hit),
            None
        );

        // `driver_retained_data` is `None` or `Some(false)` -> silent even above threshold.
        assert_eq!(
            format_pipeline_cache_zero_hit_warning(None, &at_threshold),
            None
        );
        assert_eq!(
            format_pipeline_cache_zero_hit_warning(Some(false), &at_threshold),
            None
        );
    }
}
