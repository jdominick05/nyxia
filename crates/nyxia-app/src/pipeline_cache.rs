//! Persistent Vulkan `VkPipelineCache` loading, atomic saving, and teardown guard helper.

use std::ffi::{OsStr, OsString};
use std::fs::File;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use anyhow::Result;
use gantry_host::vkhost::{PipelineCacheInitStatus, PipelineCacheRejectReason, VkHost};
use gantry_host_api::GpuResult;

use crate::boot_summary::{PipelineCacheSummary, ends_with_path_separator, write_bytes_atomic};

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

/// Safe default save threshold protecting existing `<= 4 GiB` caches on drivers with a 32-bit
/// `VkPipelineCache` initial-data size limit (`u32::MAX` bytes).
pub(crate) const MAX_PORTABLE_PIPELINE_CACHE_SAVE_BYTES: usize = u32::MAX as usize;

/// Environment variable opting in to overwriting a working `<= 4 GiB` cache with a `> 4 GiB` blob.
pub(crate) const PIPELINE_CACHE_ALLOW_OVER_4GIB_ENV: &str = "NYXIA_PIPELINE_CACHE_ALLOW_OVER_4GIB";

/// Parse an override value for [`PIPELINE_CACHE_ALLOW_OVER_4GIB_ENV`].
///
/// Accepts `"1"`, `"true"`, or `"yes"` (ASCII case-insensitive, whitespace trimmed).
pub(crate) fn parse_allow_over_4gib_override(raw: Option<&OsStr>) -> bool {
    let Some(text) = raw.and_then(OsStr::to_str) else {
        return false;
    };
    matches!(
        text.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "yes"
    )
}

/// Subset of [`PipelineCacheSummary`] threaded into [`PipelineCacheSaver`] for safe teardown saves.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct PipelineCacheInitInfo {
    pub(crate) supplied_bytes: u64,
    pub(crate) post_init_bytes: Option<u64>,
    pub(crate) driver_retained_data: Option<bool>,
    pub(crate) replaced_with_empty: bool,
}

impl PipelineCacheInitInfo {
    /// Extract teardown guard metadata from a [`PipelineCacheSummary`].
    pub(crate) const fn from_summary(summary: &PipelineCacheSummary) -> Self {
        Self {
            supplied_bytes: summary.supplied_bytes,
            post_init_bytes: summary.post_init_bytes,
            driver_retained_data: summary.driver_retained_data,
            replaced_with_empty: summary.replaced_with_empty,
        }
    }
}

/// Environment variable overriding (or disabling) the default GUI pipeline cache path.
pub(crate) const PIPELINE_CACHE_ENV: &str = "NYXIA_PIPELINE_CACHE";

/// File name used under the platform user cache directory for GUI sessions.
const CACHE_SUBDIR: &str = "nyxia";
const CACHE_FILE_NAME: &str = "vk_pipeline_cache.bin";

type PipelineCacheFetchFn = Box<dyn FnOnce() -> GpuResult<Vec<u8>> + Send>;
type PipelineCacheDirtyFn = Box<dyn Fn() -> bool + Send>;
type PipelineCacheWarnFn = Box<dyn FnMut(&str) + Send>;
type PipelineCacheDiagFn = Box<dyn FnMut(&str) + Send>;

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
fn load_pipeline_cache_bytes_with_cap(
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

fn oversize_save_warning(max_bytes: usize) -> String {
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

fn save_pipeline_cache_atomic_with_cap(path: &Path, bytes: &[u8], max_bytes: usize) -> Result<()> {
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

/// One-shot, idempotent `VkPipelineCache` persister invoked during session teardown.
///
/// Holds an `Arc<VkHost>` (via the capture closure) so `vkGetPipelineCacheData` can run safely
/// after `SessionHostGpu` is revoked and before `vkDestroyPipelineCache` runs on final drop.
pub(crate) struct PipelineCacheSaver {
    path: PathBuf,
    max_bytes: usize,
    safe_save_limit_bytes: usize,
    allow_over_safe_limit: bool,
    init_info: PipelineCacheInitInfo,
    pipeline_creations: Option<Arc<AtomicU64>>,
    dirty_fn: Option<PipelineCacheDirtyFn>,
    fetch_fn: Option<PipelineCacheFetchFn>,
    warn_fn: PipelineCacheWarnFn,
    diag_fn: PipelineCacheDiagFn,
}

impl PipelineCacheSaver {
    /// Construct a saver that queries `vk_host.pipeline_cache_data()` and logs privacy-safe
    /// warnings to stderr on failure.
    pub(crate) fn for_vk_host(path: PathBuf, vk_host: Arc<VkHost>) -> Self {
        Self::for_vk_host_with_warn(path, vk_host, |msg| {
            eprintln!("[nyxia-pipeline-cache] warning: {msg}");
        })
    }

    /// Construct a saver that queries `vk_host.pipeline_cache_data()` and routes privacy-safe
    /// warnings to `warn`.
    pub(crate) fn for_vk_host_with_warn<W>(path: PathBuf, vk_host: Arc<VkHost>, warn: W) -> Self
    where
        W: FnMut(&str) + Send + 'static,
    {
        let allow_over_safe_limit = parse_allow_over_4gib_override(
            std::env::var_os(PIPELINE_CACHE_ALLOW_OVER_4GIB_ENV).as_deref(),
        );
        let vk_host_dirty = Arc::clone(&vk_host);
        Self {
            path,
            max_bytes: MAX_PIPELINE_CACHE_BYTES,
            safe_save_limit_bytes: MAX_PORTABLE_PIPELINE_CACHE_SAVE_BYTES,
            allow_over_safe_limit,
            init_info: PipelineCacheInitInfo::default(),
            pipeline_creations: None,
            dirty_fn: Some(Box::new(move || vk_host_dirty.pipeline_cache_dirty())),
            fetch_fn: Some(Box::new(move || vk_host.pipeline_cache_data())),
            warn_fn: Box::new(warn),
            diag_fn: Box::new(|msg| eprintln!("{msg}")),
        }
    }

    /// Attach a shared pipeline-creation counter so clean exits with `0` new pipelines
    /// skip `vkGetPipelineCacheData` and disk rewrite entirely.
    pub(crate) fn set_pipeline_creations(&mut self, counter: Arc<AtomicU64>) {
        self.pipeline_creations = Some(counter);
    }

    /// Record cache initialization metadata used to guard against overwriting working `<= 4 GiB`
    /// caches and to skip rewriting an unchanged warm cache file.
    pub(crate) fn set_init_info(&mut self, info: PipelineCacheInitInfo) {
        self.init_info = info;
    }

    #[cfg(test)]
    pub(crate) fn with_fetcher<F, W>(path: PathBuf, fetch: F, warn: W) -> Self
    where
        F: FnOnce() -> GpuResult<Vec<u8>> + Send + 'static,
        W: FnMut(&str) + Send + 'static,
    {
        Self::with_fetcher_and_cap(path, MAX_PIPELINE_CACHE_BYTES, fetch, warn)
    }

    #[cfg(test)]
    fn with_fetcher_and_cap<F, W>(path: PathBuf, max_bytes: usize, fetch: F, warn: W) -> Self
    where
        F: FnOnce() -> GpuResult<Vec<u8>> + Send + 'static,
        W: FnMut(&str) + Send + 'static,
    {
        Self {
            path,
            max_bytes,
            safe_save_limit_bytes: MAX_PORTABLE_PIPELINE_CACHE_SAVE_BYTES,
            allow_over_safe_limit: false,
            init_info: PipelineCacheInitInfo::default(),
            pipeline_creations: None,
            dirty_fn: None,
            fetch_fn: Some(Box::new(fetch)),
            warn_fn: Box::new(warn),
            diag_fn: Box::new(|msg| eprintln!("{msg}")),
        }
    }

    #[cfg(test)]
    fn set_dirty_fn<D>(&mut self, dirty: D)
    where
        D: Fn() -> bool + Send + 'static,
    {
        self.dirty_fn = Some(Box::new(dirty));
    }

    #[cfg(test)]
    fn set_safe_save_limit(&mut self, limit_bytes: usize, allow_over_safe_limit: bool) {
        self.safe_save_limit_bytes = limit_bytes;
        self.allow_over_safe_limit = allow_over_safe_limit;
    }

    #[cfg(test)]
    fn set_diag_fn<D>(&mut self, diag: D)
    where
        D: FnMut(&str) + Send + 'static,
    {
        self.diag_fn = Box::new(diag);
    }

    /// Persist the cache at most once, releasing the captured `Arc<VkHost>` immediately after.
    ///
    /// When a pipeline-creation counter is attached and still `0`, skips fetching and writing
    /// (the existing on-disk seed remains a valid superset for the next run).
    /// When a dirty callback is attached (`VkHost::pipeline_cache_dirty`), checks it *before*
    /// calling `vkGetPipelineCacheData` (a completed fetch clears the dirty epoch) and logs
    /// `skipped=not_dirty` when `!dirty`, init was accepted (`!replaced_with_empty`), and a
    /// non-empty cache file already exists on disk.
    /// Also skips overwriting a working `<= 4 GiB` cache with a `> 4 GiB` blob unless
    /// `NYXIA_PIPELINE_CACHE_ALLOW_OVER_4GIB=1` is set, and skips rewriting an identical-size
    /// warm cache when `driver_retained_data == Some(true)`.
    /// Never panics or propagates errors; failures emit a privacy-safe warning via the configured
    /// callback.
    pub(crate) fn save_once(&mut self) {
        let Some(fetch) = self.fetch_fn.take() else {
            return;
        };
        let dirty_fn = self.dirty_fn.take();
        if let Some(counter) = self.pipeline_creations.take()
            && counter.load(Ordering::Acquire) == 0
        {
            drop(dirty_fn);
            drop(fetch);
            return;
        }
        if let Some(dirty) = dirty_fn.as_ref()
            && !dirty()
            && !self.init_info.replaced_with_empty
        {
            let existing_len = std::fs::metadata(&self.path)
                .ok()
                .filter(|m| m.is_file())
                .map(|m| m.len());
            if let Some(bytes) = existing_len.filter(|&len| len > 0) {
                let diag =
                    format!("[nyxia-app] pipeline_cache save skipped=not_dirty bytes={bytes}");
                (self.diag_fn)(&diag);
                drop(dirty_fn);
                drop(fetch);
                return;
            }
        }
        drop(dirty_fn);
        let bytes = match fetch() {
            Ok(bytes) => bytes,
            Err(_) => {
                (self.warn_fn)("failed to serialize VkPipelineCache");
                return;
            }
        };
        if bytes.is_empty() {
            return;
        }
        if bytes.len() > self.max_bytes {
            (self.warn_fn)(&oversize_save_warning(self.max_bytes));
            return;
        }
        let existing_len = std::fs::metadata(&self.path)
            .ok()
            .filter(|m| m.is_file())
            .map(|m| m.len());
        let safe_limit_u64 = self.safe_save_limit_bytes as u64;
        if bytes.len() > self.safe_save_limit_bytes && !self.allow_over_safe_limit {
            let has_working_file_under_limit =
                existing_len.is_some_and(|len| len > 0 && len <= safe_limit_u64);
            let warm_retained_under_limit = self.init_info.supplied_bytes > 0
                && self.init_info.supplied_bytes <= safe_limit_u64
                && self.init_info.driver_retained_data == Some(true);
            if has_working_file_under_limit || warm_retained_under_limit {
                let diag = format!(
                    "[nyxia-app] pipeline_cache save skipped=exceeds_safe_limit bytes={} existing_bytes={}",
                    bytes.len(),
                    existing_len.unwrap_or(0)
                );
                (self.diag_fn)(&diag);
                (self.warn_fn)(&diag);
                return;
            }
        }
        if self.init_info.driver_retained_data == Some(true) && self.init_info.supplied_bytes > 0 {
            let baseline_bytes = self
                .init_info
                .post_init_bytes
                .unwrap_or(self.init_info.supplied_bytes);
            let new_bytes = bytes.len() as u64;
            if new_bytes == baseline_bytes && existing_len == Some(new_bytes) {
                let diag = format!(
                    "[nyxia-app] pipeline_cache save skipped=unchanged_size bytes={new_bytes}"
                );
                (self.diag_fn)(&diag);
                return;
            }
        }
        let save_res = if self.max_bytes == MAX_PIPELINE_CACHE_BYTES {
            save_pipeline_cache_atomic(&self.path, &bytes)
        } else {
            save_pipeline_cache_atomic_with_cap(&self.path, &bytes, self.max_bytes)
        };
        drop(bytes);
        if save_res.is_err() {
            (self.warn_fn)("failed to save pipeline cache");
        }
    }
}

/// Resolve the persistent SPIR-V shader cache path from explicit `--shader-cache` or sibling
/// `<pipeline-cache>.spvcache` when `--pipeline-cache` is supplied.
pub(crate) fn resolve_shader_cache_path(
    shader_cache_override: Option<&Path>,
    pipeline_cache_path: Option<&Path>,
) -> Option<PathBuf> {
    if let Some(explicit) = shader_cache_override {
        return Some(explicit.to_path_buf());
    }
    pipeline_cache_path.map(nyxia_d3d12::sibling_shader_cache_path)
}

/// Resolve effective `(pipeline_cache_path, shader_cache_path)` for GUI launches.
///
/// Honors explicit CLI overrides even if the config toggle is off; otherwise uses
/// `default_gui_pipeline_cache_path()` and its sibling `.spvcache` when `shader_cache_enabled` is
/// `true`.
pub(crate) fn resolve_gui_cache_paths(
    shader_cache_enabled: bool,
    pipeline_cache_override: Option<PathBuf>,
    shader_cache_override: Option<PathBuf>,
) -> (Option<PathBuf>, Option<PathBuf>) {
    let pipeline_path = pipeline_cache_override.or_else(|| {
        if shader_cache_enabled {
            default_gui_pipeline_cache_path()
        } else {
            None
        }
    });
    let shader_path = shader_cache_override.or_else(|| {
        pipeline_path
            .as_deref()
            .map(nyxia_d3d12::sibling_shader_cache_path)
    });
    (pipeline_path, shader_path)
}

/// Format a concise, privacy-safe stderr diagnostic for loading a persistent `ShaderCache`.
pub(crate) fn format_shader_cache_load_diagnostic(
    outcome: nyxia_d3d12::ShaderDiskCacheLoadOutcome,
) -> String {
    format!(
        "[nyxia-app] shader_cache load status={} file_bytes={} compiled={} exceeded_budget={} failed={}",
        outcome.status.as_str(),
        outcome.file_bytes,
        outcome.loaded_compiled,
        outcome.loaded_exceeded_budget,
        outcome.loaded_failed,
    )
}

/// Format a concise, privacy-safe stderr diagnostic for saving a persistent `ShaderCache`.
pub(crate) fn format_shader_cache_save_diagnostic(
    outcome: nyxia_d3d12::ShaderDiskCacheSaveOutcome,
    stats: nyxia_d3d12::ShaderCacheStats,
) -> String {
    format!(
        "[nyxia-app] shader_cache save saved={} entries={} bytes={} truncated={} hits={} misses={} negative_hits={} budget_hits={}",
        outcome.saved,
        outcome.saved_entries,
        outcome.saved_bytes,
        outcome.truncated_at_cap,
        stats.hits,
        stats.misses,
        stats.negative_hits,
        stats.budget_hits,
    )
}

/// Default interval between background persistent `ShaderCache` checkpoint writes.
pub(crate) const SHADER_CACHE_CHECKPOINT_INTERVAL: Duration = Duration::from_secs(30);

/// Format a concise, privacy-safe stderr diagnostic for a background `ShaderCache` checkpoint save.
pub(crate) fn format_shader_cache_checkpoint_diagnostic(
    outcome: nyxia_d3d12::ShaderDiskCacheSaveOutcome,
    stats: nyxia_d3d12::ShaderCacheStats,
) -> String {
    format!(
        "[nyxia-app] shader_cache checkpoint saved={} entries={} bytes={} truncated={} hits={} misses={} negative_hits={} budget_hits={}",
        outcome.saved,
        outcome.saved_entries,
        outcome.saved_bytes,
        outcome.truncated_at_cap,
        stats.hits,
        stats.misses,
        stats.negative_hits,
        stats.budget_hits,
    )
}

/// One-shot, idempotent persistent `ShaderCache` saver with periodic background checkpoints.
pub(crate) struct ShaderCacheSaver {
    path: PathBuf,
    cache: Arc<nyxia_d3d12::ShaderCache>,
    load_outcome: nyxia_d3d12::ShaderDiskCacheLoadOutcome,
    last_saved_outcome: Arc<Mutex<Option<nyxia_d3d12::ShaderDiskCacheSaveOutcome>>>,
    stop_signal: Arc<(Mutex<bool>, Condvar)>,
    checkpoint_thread: Option<std::thread::JoinHandle<()>>,
    did_save: bool,
    warn_fn: PipelineCacheWarnFn,
}

impl ShaderCacheSaver {
    /// Construct a saver that writes `cache` atomically to `path` on a periodic checkpoint
    /// interval and once on teardown, logging privacy-safe diagnostics to stderr.
    pub(crate) fn new(
        path: PathBuf,
        cache: Arc<nyxia_d3d12::ShaderCache>,
        load_outcome: nyxia_d3d12::ShaderDiskCacheLoadOutcome,
    ) -> Self {
        Self::with_warn(path, cache, load_outcome, |msg| {
            eprintln!("[nyxia-shader-cache] warning: {msg}");
        })
    }

    /// Construct a saver routing privacy-safe warnings to `warn` with the default checkpoint
    /// interval ([`SHADER_CACHE_CHECKPOINT_INTERVAL`]).
    pub(crate) fn with_warn<W>(
        path: PathBuf,
        cache: Arc<nyxia_d3d12::ShaderCache>,
        load_outcome: nyxia_d3d12::ShaderDiskCacheLoadOutcome,
        warn: W,
    ) -> Self
    where
        W: FnMut(&str) + Send + 'static,
    {
        Self::with_checkpoint_interval(
            path,
            cache,
            load_outcome,
            SHADER_CACHE_CHECKPOINT_INTERVAL,
            warn,
        )
    }

    /// Construct a saver with an explicit checkpoint interval (also used by unit tests).
    pub(crate) fn with_checkpoint_interval<W>(
        path: PathBuf,
        cache: Arc<nyxia_d3d12::ShaderCache>,
        load_outcome: nyxia_d3d12::ShaderDiskCacheLoadOutcome,
        interval: Duration,
        warn: W,
    ) -> Self
    where
        W: FnMut(&str) + Send + 'static,
    {
        let last_saved_outcome = Arc::new(Mutex::new(None));
        let stop_signal = Arc::new((Mutex::new(false), Condvar::new()));

        let bg_path = path.clone();
        let bg_cache = Arc::clone(&cache);
        let bg_last = Arc::clone(&last_saved_outcome);
        let bg_stop = Arc::clone(&stop_signal);
        let checkpoint_thread = std::thread::Builder::new()
            .name("nyxia-shader-cache-checkpoint".to_string())
            .spawn(move || {
                let (lock, cvar) = &*bg_stop;
                let mut stopped = lock.lock().unwrap_or_else(|p| p.into_inner());
                loop {
                    if *stopped {
                        break;
                    }
                    let (guard, wait_res) = cvar
                        .wait_timeout(stopped, interval)
                        .unwrap_or_else(|p| p.into_inner());
                    stopped = guard;
                    if *stopped {
                        break;
                    }
                    if !wait_res.timed_out() || !bg_cache.is_dirty() {
                        continue;
                    }
                    drop(stopped);
                    match bg_cache.checkpoint_to_path(&bg_path) {
                        Ok(outcome) => {
                            if outcome.saved {
                                *bg_last.lock().unwrap_or_else(|p| p.into_inner()) = Some(outcome);
                                let diag = format_shader_cache_checkpoint_diagnostic(
                                    outcome,
                                    bg_cache.stats(),
                                );
                                if std::env::var_os("NYXIA_TRACE").is_none() {
                                    eprintln!("{diag}");
                                }
                            }
                        }
                        Err(_) => {
                            eprintln!("[nyxia-shader-cache] warning: checkpoint save failed");
                        }
                    }
                    stopped = lock.lock().unwrap_or_else(|p| p.into_inner());
                }
            })
            .ok();

        Self {
            path,
            cache,
            load_outcome,
            last_saved_outcome,
            stop_signal,
            checkpoint_thread,
            did_save: false,
            warn_fn: Box::new(warn),
        }
    }

    fn stop_checkpoint_thread(&mut self) {
        let (lock, cvar) = &*self.stop_signal;
        *lock.lock().unwrap_or_else(|p| p.into_inner()) = true;
        cvar.notify_all();
        if let Some(handle) = self.checkpoint_thread.take() {
            let _ = handle.join();
        }
    }

    /// Stop the background checkpoint thread and persist the shader cache at most once if dirty.
    pub(crate) fn save_once(&mut self) {
        if self.did_save {
            return;
        }
        self.did_save = true;
        self.stop_checkpoint_thread();
        match self.cache.checkpoint_to_path(&self.path) {
            Ok(outcome) => {
                if outcome.saved {
                    *self
                        .last_saved_outcome
                        .lock()
                        .unwrap_or_else(|p| p.into_inner()) = Some(outcome);
                }
                let diag_outcome = if outcome.saved {
                    outcome
                } else {
                    self.last_saved_outcome
                        .lock()
                        .unwrap_or_else(|p| p.into_inner())
                        .unwrap_or(outcome)
                };
                let diag = format_shader_cache_save_diagnostic(diag_outcome, self.cache.stats());
                if std::env::var_os("NYXIA_TRACE").is_none() {
                    eprintln!("{diag}");
                }
            }
            Err(_) => {
                (self.warn_fn)("failed to save shader cache");
            }
        }
    }

    /// Clone the shared handle updated whenever a background checkpoint or teardown save completes.
    pub(crate) fn last_saved_outcome_handle(
        &self,
    ) -> Arc<Mutex<Option<nyxia_d3d12::ShaderDiskCacheSaveOutcome>>> {
        Arc::clone(&self.last_saved_outcome)
    }

    /// Build a privacy-safe [`crate::boot_summary::ShaderCacheSummary`] reflecting current stats
    /// and the latest successful checkpoint or teardown save outcome.
    pub(crate) fn summary(&self) -> crate::boot_summary::ShaderCacheSummary {
        let saved_outcome = *self
            .last_saved_outcome
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        crate::boot_summary::ShaderCacheSummary::from_outcomes(
            self.load_outcome,
            self.cache.stats(),
            saved_outcome,
        )
    }
}

impl Drop for ShaderCacheSaver {
    fn drop(&mut self) {
        self.save_once();
    }
}

/// Resolve the persistent pipeline usage journal path: the sibling
/// `<pipeline-cache>.pipeline_usage.bin` of the pipeline cache, or `None` when no pipeline cache
/// is configured or `NYXIA_PIPELINE_USAGE_DISABLE` turns the journal off (A/B diagnostic toggle).
///
/// The journal is deliberately global (not per title): it is only a prewarm hint keyed by
/// content digests, so cross-title collisions are negligible and concurrent sessions sharing one
/// file degrade to last-writer-wins.
pub(crate) fn resolve_usage_journal_path(pipeline_cache_path: Option<&Path>) -> Option<PathBuf> {
    resolve_usage_journal_path_with(pipeline_cache_path, nyxia_d3d12::usage_journal_disabled())
}

pub(crate) fn resolve_usage_journal_path_with(
    pipeline_cache_path: Option<&Path>,
    disabled: bool,
) -> Option<PathBuf> {
    if disabled {
        return None;
    }
    pipeline_cache_path.map(nyxia_d3d12::sibling_pipeline_usage_path)
}

/// Load the usage journal at `path`, failing closed to an empty journal on any defect.
pub(crate) fn load_usage_journal(
    path: &Path,
) -> (
    Arc<nyxia_d3d12::PipelineUsageJournal>,
    nyxia_d3d12::UsageLoadOutcome,
) {
    let (journal, outcome) = nyxia_d3d12::PipelineUsageJournal::load_from_path(
        path,
        nyxia_d3d12::prewarm_usage_cap_from_env(),
    );
    (Arc::new(journal), outcome)
}

/// Format a concise, privacy-safe stderr diagnostic for loading the pipeline usage journal.
pub(crate) fn format_usage_journal_load_diagnostic(
    outcome: nyxia_d3d12::UsageLoadOutcome,
) -> String {
    format!(
        "[nyxia-app] pipeline_usage load status={} file_bytes={} entries={}",
        outcome.status.as_str(),
        outcome.file_bytes,
        outcome.entries,
    )
}

/// Default interval between background usage journal checkpoint writes.
pub(crate) const USAGE_JOURNAL_CHECKPOINT_INTERVAL: Duration = SHADER_CACHE_CHECKPOINT_INTERVAL;

/// Atomically persist the journal when something changed since the last checkpoint.
///
/// Returns `Ok(true)` when a file was written. A failed write re-marks the journal dirty so the
/// next checkpoint retries.
pub(crate) fn checkpoint_usage_journal(
    path: &Path,
    journal: &nyxia_d3d12::PipelineUsageJournal,
) -> Result<bool> {
    let Some(bytes) = journal.take_save_bytes() else {
        return Ok(false);
    };
    match write_bytes_atomic(path, &bytes, "--pipeline-cache", true) {
        Ok(()) => Ok(true),
        Err(err) => {
            journal.mark_dirty();
            Err(err)
        }
    }
}

/// One-shot, idempotent usage journal saver with periodic dirty-only background checkpoints,
/// mirroring [`ShaderCacheSaver`].
pub(crate) struct UsageJournalSaver {
    path: PathBuf,
    journal: Arc<nyxia_d3d12::PipelineUsageJournal>,
    stop_signal: Arc<(Mutex<bool>, Condvar)>,
    checkpoint_thread: Option<std::thread::JoinHandle<()>>,
    did_save: bool,
    warn_fn: PipelineCacheWarnFn,
}

impl UsageJournalSaver {
    /// Construct a saver routing privacy-safe warnings to stderr with the default interval.
    pub(crate) fn new(path: PathBuf, journal: Arc<nyxia_d3d12::PipelineUsageJournal>) -> Self {
        Self::with_warn(path, journal, |msg| {
            eprintln!("[nyxia-pipeline-usage] warning: {msg}");
        })
    }

    /// Construct a saver routing warnings to `warn` with the default checkpoint interval.
    pub(crate) fn with_warn<W>(
        path: PathBuf,
        journal: Arc<nyxia_d3d12::PipelineUsageJournal>,
        warn: W,
    ) -> Self
    where
        W: FnMut(&str) + Send + 'static,
    {
        Self::with_checkpoint_interval(path, journal, USAGE_JOURNAL_CHECKPOINT_INTERVAL, warn)
    }

    /// Construct a saver with an explicit checkpoint interval (also used by unit tests).
    pub(crate) fn with_checkpoint_interval<W>(
        path: PathBuf,
        journal: Arc<nyxia_d3d12::PipelineUsageJournal>,
        interval: Duration,
        warn: W,
    ) -> Self
    where
        W: FnMut(&str) + Send + 'static,
    {
        let stop_signal = Arc::new((Mutex::new(false), Condvar::new()));
        let bg_path = path.clone();
        let bg_journal = Arc::clone(&journal);
        let bg_stop = Arc::clone(&stop_signal);
        let checkpoint_thread = std::thread::Builder::new()
            .name("nyxia-pipeline-usage-checkpoint".to_string())
            .spawn(move || {
                let (lock, cvar) = &*bg_stop;
                let mut stopped = lock.lock().unwrap_or_else(|p| p.into_inner());
                loop {
                    if *stopped {
                        break;
                    }
                    let (guard, wait_res) = cvar
                        .wait_timeout(stopped, interval)
                        .unwrap_or_else(|p| p.into_inner());
                    stopped = guard;
                    if *stopped {
                        break;
                    }
                    if !wait_res.timed_out() || !bg_journal.is_dirty() {
                        continue;
                    }
                    drop(stopped);
                    if checkpoint_usage_journal(&bg_path, &bg_journal).is_err() {
                        eprintln!("[nyxia-pipeline-usage] warning: checkpoint save failed");
                    }
                    stopped = lock.lock().unwrap_or_else(|p| p.into_inner());
                }
            })
            .ok();
        Self {
            path,
            journal,
            stop_signal,
            checkpoint_thread,
            did_save: false,
            warn_fn: Box::new(warn),
        }
    }

    fn stop_checkpoint_thread(&mut self) {
        let (lock, cvar) = &*self.stop_signal;
        *lock.lock().unwrap_or_else(|p| p.into_inner()) = true;
        cvar.notify_all();
        if let Some(handle) = self.checkpoint_thread.take() {
            let _ = handle.join();
        }
    }

    /// Stop the background checkpoint thread and persist the journal at most once if dirty.
    pub(crate) fn save_once(&mut self) {
        if self.did_save {
            return;
        }
        self.did_save = true;
        self.stop_checkpoint_thread();
        if checkpoint_usage_journal(&self.path, &self.journal).is_err() {
            (self.warn_fn)("failed to save pipeline usage journal");
        }
    }
}

impl Drop for UsageJournalSaver {
    fn drop(&mut self) {
        self.save_once();
    }
}

/// Snapshot of on-disk persistent shader & pipeline cache sizes for the GUI Settings tab.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct DiskCacheSnapshot {
    pub(crate) pipeline_path: Option<PathBuf>,
    pub(crate) pipeline_bytes: u64,
    pub(crate) shader_path: Option<PathBuf>,
    pub(crate) shader_bytes: u64,
    pub(crate) shader_entries: Option<u32>,
    pub(crate) shader_matches_build: Option<bool>,
}

/// Inspect on-disk sizes and header metadata without loading cache payloads into memory.
pub(crate) fn inspect_disk_caches(
    pipeline_path: Option<&Path>,
    shader_path: Option<&Path>,
) -> DiskCacheSnapshot {
    let pipeline_bytes = pipeline_path
        .and_then(|p| std::fs::metadata(p).ok())
        .filter(|m| m.is_file())
        .map_or(0, |m| m.len());
    let (shader_bytes, shader_entries, shader_matches_build) = match shader_path {
        Some(p) => {
            let base_bytes = std::fs::metadata(p)
                .ok()
                .filter(|m| m.is_file())
                .map_or(0, |m| m.len());
            let wal_bytes = std::fs::metadata(nyxia_d3d12::sibling_shader_cache_wal_path(p))
                .ok()
                .filter(|m| m.is_file())
                .map_or(0, |m| m.len());
            let info = nyxia_d3d12::inspect_shader_cache_header(p);
            (
                base_bytes.saturating_add(wal_bytes),
                info.map(|i| i.entry_count),
                info.map(|i| i.matches_current_build),
            )
        }
        None => (0, None, None),
    };
    DiskCacheSnapshot {
        pipeline_path: pipeline_path.map(Path::to_path_buf),
        pipeline_bytes,
        shader_path: shader_path.map(Path::to_path_buf),
        shader_bytes,
        shader_entries,
        shader_matches_build,
    }
}

/// Delete existing pipeline cache, SPIR-V shader cache, and sibling `.wal` files,
/// returning `(files_removed, bytes_freed)`.
pub(crate) fn clear_disk_caches(
    pipeline_path: Option<&Path>,
    shader_path: Option<&Path>,
) -> std::result::Result<(usize, u64), String> {
    let wal_path = shader_path.map(nyxia_d3d12::sibling_shader_cache_wal_path);
    let mut removed = 0usize;
    let mut freed = 0u64;
    for path in [pipeline_path, shader_path, wal_path.as_deref()]
        .into_iter()
        .flatten()
    {
        let meta = match std::fs::metadata(path) {
            Ok(m) => m,
            Err(err) if err.kind() == ErrorKind::NotFound => continue,
            Err(err) => return Err(format!("failed to inspect cache file: {err}")),
        };
        if !meta.is_file() {
            continue;
        }
        let len = meta.len();
        std::fs::remove_file(path).map_err(|err| format!("failed to remove cache file: {err}"))?;
        removed += 1;
        freed = freed.saturating_add(len);
    }
    Ok((removed, freed))
}

/// Format a byte count into a compact human-readable string (`B`, `KiB`, `MiB`, `GiB`).
pub(crate) fn format_bytes_human(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    let b = bytes as f64;
    if bytes >= 1024 * 1024 * 1024 {
        format!("{:.2} GiB", b / GIB)
    } else if bytes >= 1024 * 1024 {
        format!("{:.1} MiB", b / MIB)
    } else if bytes >= 1024 {
        format!("{:.1} KiB", b / KIB)
    } else {
        format!("{bytes} B")
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    use gantry_host_api::GpuError;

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
    fn saver_save_once_skips_oversize_with_privacy_safe_warning() {
        let dir = unique_temp_dir("saver-oversize");
        let path = dir.join("vk_cache.bin");
        save_pipeline_cache_atomic_with_cap(&path, b"keep-me", 64).unwrap();

        let calls = Arc::new(AtomicUsize::new(0));
        let warnings = Arc::new(Mutex::new(Vec::<String>::new()));
        let calls_bg = Arc::clone(&calls);
        let warnings_bg = Arc::clone(&warnings);
        let mut saver = PipelineCacheSaver::with_fetcher_and_cap(
            path.clone(),
            64,
            move || {
                calls_bg.fetch_add(1, Ordering::Relaxed);
                Ok(vec![0xAAu8; 65])
            },
            move |msg| warnings_bg.lock().unwrap().push(msg.to_string()),
        );
        saver.save_once();
        saver.save_once();

        assert_eq!(calls.load(Ordering::Relaxed), 1);
        let recorded = warnings.lock().unwrap();
        assert_eq!(recorded.len(), 1);
        assert!(recorded[0].contains("exceeds"), "{}", recorded[0]);
        assert!(recorded[0].contains("skipping save"), "{}", recorded[0]);
        assert!(
            !recorded[0].contains(&dir.to_string_lossy().to_string()),
            "{}",
            recorded[0]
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

        // Exact cap succeeds silently via PipelineCacheSaver.
        let ok_warnings = Arc::new(Mutex::new(Vec::<String>::new()));
        let ok_warnings_bg = Arc::clone(&ok_warnings);
        let mut ok_saver = PipelineCacheSaver::with_fetcher_and_cap(
            path.clone(),
            64,
            || Ok(vec![0x42u8; 64]),
            move |msg| ok_warnings_bg.lock().unwrap().push(msg.to_string()),
        );
        ok_saver.save_once();
        assert!(ok_warnings.lock().unwrap().is_empty());
        assert_eq!(
            load_pipeline_cache_bytes_with_cap(&path, 64),
            Ok(vec![0x42u8; 64])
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
    fn saver_save_once_is_idempotent_and_logs_privacy_safe_warnings() {
        let dir = unique_temp_dir("saver");
        let path = dir.join("vk_cache.bin");
        let calls = Arc::new(AtomicUsize::new(0));
        let warnings = Arc::new(Mutex::new(Vec::<String>::new()));

        let calls_bg = Arc::clone(&calls);
        let warnings_bg = Arc::clone(&warnings);
        let mut saver = PipelineCacheSaver::with_fetcher(
            path.clone(),
            move || {
                calls_bg.fetch_add(1, Ordering::Relaxed);
                Ok(b"saved-bytes".to_vec())
            },
            move |msg| warnings_bg.lock().unwrap().push(msg.to_string()),
        );
        saver.save_once();
        saver.save_once();
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        assert_eq!(
            load_pipeline_cache_bytes(&path),
            Ok(b"saved-bytes".to_vec())
        );
        assert!(warnings.lock().unwrap().is_empty());

        // Fetch error produces a privacy-safe warning and preserves the existing cache.
        let warnings_err = Arc::new(Mutex::new(Vec::<String>::new()));
        let warnings_err_bg = Arc::clone(&warnings_err);
        let mut err_saver = PipelineCacheSaver::with_fetcher(
            path.clone(),
            || Err(GpuError::InvalidArgument("secret-host-path")),
            move |msg| warnings_err_bg.lock().unwrap().push(msg.to_string()),
        );
        err_saver.save_once();
        err_saver.save_once();
        let recorded = warnings_err.lock().unwrap();
        assert_eq!(recorded.len(), 1);
        assert!(!recorded[0].contains("secret-host-path"));
        assert!(!recorded[0].contains(&dir.to_string_lossy().to_string()));
        assert_eq!(
            load_pipeline_cache_bytes(&path),
            Ok(b"saved-bytes".to_vec())
        );

        // Empty bytes do not overwrite existing valid cache and emit no warning.
        let warnings_empty = Arc::new(Mutex::new(Vec::<String>::new()));
        let warnings_empty_bg = Arc::clone(&warnings_empty);
        let mut empty_saver = PipelineCacheSaver::with_fetcher(
            path.clone(),
            || Ok(Vec::new()),
            move |msg| warnings_empty_bg.lock().unwrap().push(msg.to_string()),
        );
        empty_saver.save_once();
        assert!(warnings_empty.lock().unwrap().is_empty());
        assert_eq!(
            load_pipeline_cache_bytes(&path),
            Ok(b"saved-bytes".to_vec())
        );

        // Save error (target is a directory) emits a privacy-safe warning without host path.
        let warnings_io = Arc::new(Mutex::new(Vec::<String>::new()));
        let warnings_io_bg = Arc::clone(&warnings_io);
        let mut io_saver = PipelineCacheSaver::with_fetcher(
            dir.clone(),
            || Ok(b"data".to_vec()),
            move |msg| warnings_io_bg.lock().unwrap().push(msg.to_string()),
        );
        io_saver.save_once();
        let io_recorded = warnings_io.lock().unwrap();
        assert_eq!(io_recorded.len(), 1);
        assert!(!io_recorded[0].contains(&dir.to_string_lossy().to_string()));

        let _ = fs::remove_dir_all(&dir);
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
}

#[cfg(test)]
mod shader_cache_helper_tests {
    use std::fs;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use gantry_host_api::pipeline::ShaderStage;

    use super::*;

    fn unique_temp_dir(label: &str) -> PathBuf {
        static NEXT_ID: AtomicUsize = AtomicUsize::new(0);
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "nyxia-shader-cache-helpers-{label}-{}-{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[test]
    fn resolve_paths_and_gui_toggle_behavior() {
        let pc = PathBuf::from("cache/vk_pipeline_cache.bin");
        let sc = PathBuf::from("custom/shaders.spvcache");

        assert_eq!(
            resolve_shader_cache_path(Some(&sc), Some(&pc)),
            Some(sc.clone())
        );
        assert_eq!(
            resolve_shader_cache_path(None, Some(&pc)),
            Some(PathBuf::from("cache/vk_pipeline_cache.bin.spvcache"))
        );
        assert_eq!(resolve_shader_cache_path(None, None), None);

        // Disabled with no explicit overrides skips both disk caches.
        let (eff_pc, eff_sc) = resolve_gui_cache_paths(false, None, None);
        assert_eq!(eff_pc, None);
        assert_eq!(eff_sc, None);

        // Disabled with explicit overrides still honors CLI overrides.
        let (eff_pc, eff_sc) = resolve_gui_cache_paths(false, Some(pc.clone()), None);
        assert_eq!(eff_pc, Some(pc.clone()));
        assert_eq!(
            eff_sc,
            Some(PathBuf::from("cache/vk_pipeline_cache.bin.spvcache"))
        );

        let (eff_pc, eff_sc) = resolve_gui_cache_paths(false, None, Some(sc.clone()));
        assert_eq!(eff_pc, None);
        assert_eq!(eff_sc, Some(sc));
    }

    #[test]
    fn inspect_clear_and_format_disk_caches() {
        let dir = unique_temp_dir("inspect-clear");
        let pc_path = dir.join("vk_pipeline_cache.bin");
        let sc_path = dir.join("vk_pipeline_cache.bin.spvcache");

        fs::write(&pc_path, vec![0xAAu8; 2048]).expect("write fake pipeline cache");
        let cache = nyxia_d3d12::ShaderCache::new();
        let words: [u32; 5] = [nyxia_d3d12::SPIRV_MAGIC, 0x0001_0600, 0, 1, 0];
        let mut blob = Vec::new();
        for w in words {
            blob.extend_from_slice(&w.to_le_bytes());
        }
        cache
            .get_or_compile_with_root_info(&blob, ShaderStage::Compute, None)
            .expect("compile synthetic spirv");
        let saved = cache.save_to_path(&sc_path).expect("save shader cache");
        assert!(saved.saved);

        let wal_path = nyxia_d3d12::sibling_shader_cache_wal_path(&sc_path);
        fs::write(&wal_path, vec![0xBBu8; 512]).expect("write fake wal");

        let snap = inspect_disk_caches(Some(&pc_path), Some(&sc_path));
        assert_eq!(snap.pipeline_bytes, 2048);
        assert_eq!(snap.shader_bytes, saved.saved_bytes + 512);
        assert_eq!(snap.shader_entries, Some(1));
        assert_eq!(snap.shader_matches_build, Some(true));

        let (removed, freed) =
            clear_disk_caches(Some(&pc_path), Some(&sc_path)).expect("clear caches");
        assert_eq!(removed, 3);
        assert_eq!(freed, 2048 + saved.saved_bytes + 512);
        assert!(!pc_path.exists());
        assert!(!sc_path.exists());
        assert!(!wal_path.exists());

        // Clearing again when files are missing is a clean no-op.
        let (removed2, freed2) =
            clear_disk_caches(Some(&pc_path), Some(&sc_path)).expect("clear missing");
        assert_eq!(removed2, 0);
        assert_eq!(freed2, 0);

        assert_eq!(format_bytes_human(0), "0 B");
        assert_eq!(format_bytes_human(512), "512 B");
        assert_eq!(format_bytes_human(2048), "2.0 KiB");
        assert_eq!(format_bytes_human(5 * 1024 * 1024), "5.0 MiB");
        assert_eq!(format_bytes_human(2 * 1024 * 1024 * 1024), "2.00 GiB");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn saver_save_once_skips_when_zero_pipelines_created_and_saves_when_nonzero() {
        let dir = unique_temp_dir("clean-exit-skip");
        let path = dir.join("vk_cache.bin");
        save_pipeline_cache_atomic_with_cap(&path, b"seed-bytes", 64).unwrap();

        let zero_counter = Arc::new(AtomicU64::new(0));
        let zero_calls = Arc::new(AtomicUsize::new(0));
        let zero_calls_bg = Arc::clone(&zero_calls);
        let mut skip_saver = PipelineCacheSaver::with_fetcher(
            path.clone(),
            move || {
                zero_calls_bg.fetch_add(1, Ordering::Relaxed);
                Ok(b"new-bytes".to_vec())
            },
            |_| {},
        );
        skip_saver.set_pipeline_creations(zero_counter);
        skip_saver.save_once();
        assert_eq!(zero_calls.load(Ordering::Relaxed), 0);
        assert_eq!(fs::read(&path).unwrap(), b"seed-bytes");

        let nonzero_counter = Arc::new(AtomicU64::new(1));
        let nonzero_calls = Arc::new(AtomicUsize::new(0));
        let nonzero_calls_bg = Arc::clone(&nonzero_calls);
        let mut save_saver = PipelineCacheSaver::with_fetcher(
            path.clone(),
            move || {
                nonzero_calls_bg.fetch_add(1, Ordering::Relaxed);
                Ok(b"updated-bytes".to_vec())
            },
            |_| {},
        );
        save_saver.set_pipeline_creations(nonzero_counter);
        save_saver.save_once();
        assert_eq!(nonzero_calls.load(Ordering::Relaxed), 1);
        assert_eq!(fs::read(&path).unwrap(), b"updated-bytes");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn parse_allow_over_4gib_override_accepts_truthy_values_only() {
        assert_eq!(MAX_PORTABLE_PIPELINE_CACHE_SAVE_BYTES, u32::MAX as usize);
        assert!(!parse_allow_over_4gib_override(None));
        for falsy in ["", "   ", "0", "false", "no", "off", "maybe"] {
            assert!(
                !parse_allow_over_4gib_override(Some(OsStr::new(falsy))),
                "falsy={falsy:?}"
            );
        }
        for truthy in ["1", " 1 ", "true", "TRUE", "yes", "Yes"] {
            assert!(
                parse_allow_over_4gib_override(Some(OsStr::new(truthy))),
                "truthy={truthy:?}"
            );
        }
    }

    #[test]
    fn saver_refuses_overwrite_over_safe_limit_unless_overridden_or_no_working_file() {
        let dir = unique_temp_dir("safe-limit-guard");
        let path = dir.join("vk_cache.bin");
        save_pipeline_cache_atomic_with_cap(&path, &[0x11u8; 32], 128).unwrap();

        // Refuses to overwrite existing <= limit file when new blob exceeds safe limit.
        let diags = Arc::new(Mutex::new(Vec::<String>::new()));
        let warns = Arc::new(Mutex::new(Vec::<String>::new()));
        let diags_bg = Arc::clone(&diags);
        let warns_bg = Arc::clone(&warns);
        let mut saver = PipelineCacheSaver::with_fetcher_and_cap(
            path.clone(),
            128,
            || Ok(vec![0x22u8; 80]),
            move |msg| {
                warns_bg.lock().unwrap().push(msg.to_string());
            },
        );
        saver.set_safe_save_limit(64, false);
        saver.set_diag_fn(move |msg| diags_bg.lock().unwrap().push(msg.to_string()));
        saver.save_once();
        assert_eq!(fs::read(&path).unwrap(), vec![0x11u8; 32]);
        assert_eq!(
            diags.lock().unwrap().as_slice(),
            &[
                "[nyxia-app] pipeline_cache save skipped=exceeds_safe_limit bytes=80 existing_bytes=32"
            ]
        );
        assert_eq!(warns.lock().unwrap().len(), 1);
        assert!(!diags.lock().unwrap()[0].contains(&dir.to_string_lossy().to_string()));

        // Refuses even if on-disk file disappeared when warm data <= limit was supplied & retained.
        let missing_after_load = dir.join("removed_cache.bin");
        let diags_warm = Arc::new(Mutex::new(Vec::<String>::new()));
        let diags_warm_bg = Arc::clone(&diags_warm);
        let mut warm_guard = PipelineCacheSaver::with_fetcher_and_cap(
            missing_after_load.clone(),
            128,
            || Ok(vec![0x33u8; 80]),
            |_| {},
        );
        warm_guard.set_safe_save_limit(64, false);
        warm_guard.set_init_info(PipelineCacheInitInfo {
            supplied_bytes: 48,
            post_init_bytes: Some(48),
            driver_retained_data: Some(true),
            replaced_with_empty: false,
        });
        warm_guard.set_diag_fn(move |msg| diags_warm_bg.lock().unwrap().push(msg.to_string()));
        warm_guard.save_once();
        assert!(!missing_after_load.exists());
        assert_eq!(
            diags_warm.lock().unwrap().as_slice(),
            &[
                "[nyxia-app] pipeline_cache save skipped=exceeds_safe_limit bytes=80 existing_bytes=0"
            ]
        );

        // Opt-in override allows overwriting the existing <= limit file (still capped by max_bytes).
        let mut override_saver = PipelineCacheSaver::with_fetcher_and_cap(
            path.clone(),
            128,
            || Ok(vec![0x44u8; 80]),
            |_| {},
        );
        override_saver.set_safe_save_limit(64, true);
        override_saver.save_once();
        assert_eq!(fs::read(&path).unwrap(), vec![0x44u8; 80]);

        // No existing working <= limit file and no retained warm data -> saving > safe limit allowed.
        let fresh_path = dir.join("fresh_large.bin");
        let mut fresh_saver = PipelineCacheSaver::with_fetcher_and_cap(
            fresh_path.clone(),
            128,
            || Ok(vec![0x55u8; 80]),
            |_| {},
        );
        fresh_saver.set_safe_save_limit(64, false);
        fresh_saver.save_once();
        assert_eq!(fs::read(&fresh_path).unwrap(), vec![0x55u8; 80]);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn saver_skips_rewrite_when_warm_cache_size_unchanged() {
        let dir = unique_temp_dir("unchanged-warm-skip");
        let path = dir.join("vk_cache.bin");
        save_pipeline_cache_atomic_with_cap(&path, &[0xAAu8; 40], 128).unwrap();

        let diags = Arc::new(Mutex::new(Vec::<String>::new()));
        let warns = Arc::new(Mutex::new(Vec::<String>::new()));
        let diags_bg = Arc::clone(&diags);
        let warns_bg = Arc::clone(&warns);
        let mut skip_saver = PipelineCacheSaver::with_fetcher_and_cap(
            path.clone(),
            128,
            || Ok(vec![0xBBu8; 40]),
            move |msg| {
                warns_bg.lock().unwrap().push(msg.to_string());
            },
        );
        skip_saver.set_pipeline_creations(Arc::new(AtomicU64::new(500)));
        skip_saver.set_init_info(PipelineCacheInitInfo {
            supplied_bytes: 40,
            post_init_bytes: Some(40),
            driver_retained_data: Some(true),
            replaced_with_empty: false,
        });
        skip_saver.set_diag_fn(move |msg| diags_bg.lock().unwrap().push(msg.to_string()));
        skip_saver.save_once();
        // Existing bytes remain untouched (rewrite skipped).
        assert_eq!(fs::read(&path).unwrap(), vec![0xAAu8; 40]);
        assert!(warns.lock().unwrap().is_empty());
        assert_eq!(
            diags.lock().unwrap().as_slice(),
            &["[nyxia-app] pipeline_cache save skipped=unchanged_size bytes=40"]
        );

        // Falls back to supplied_bytes when post_init_bytes is None.
        let diags_fb = Arc::new(Mutex::new(Vec::<String>::new()));
        let diags_fb_bg = Arc::clone(&diags_fb);
        let mut fallback_skip = PipelineCacheSaver::with_fetcher_and_cap(
            path.clone(),
            128,
            || Ok(vec![0xCCu8; 40]),
            |_| {},
        );
        fallback_skip.set_init_info(PipelineCacheInitInfo {
            supplied_bytes: 40,
            post_init_bytes: None,
            driver_retained_data: Some(true),
            replaced_with_empty: false,
        });
        fallback_skip.set_diag_fn(move |msg| diags_fb_bg.lock().unwrap().push(msg.to_string()));
        fallback_skip.save_once();
        assert_eq!(fs::read(&path).unwrap(), vec![0xAAu8; 40]);
        assert_eq!(
            diags_fb.lock().unwrap().as_slice(),
            &["[nyxia-app] pipeline_cache save skipped=unchanged_size bytes=40"]
        );

        // Growing cache size DOES write to disk.
        let mut grow_saver = PipelineCacheSaver::with_fetcher_and_cap(
            path.clone(),
            128,
            || Ok(vec![0xDDu8; 48]),
            |_| {},
        );
        grow_saver.set_init_info(PipelineCacheInitInfo {
            supplied_bytes: 40,
            post_init_bytes: Some(40),
            driver_retained_data: Some(true),
            replaced_with_empty: false,
        });
        grow_saver.save_once();
        assert_eq!(fs::read(&path).unwrap(), vec![0xDDu8; 48]);

        // Unretained warm cache DOES write even at matching size.
        let mut unretained_saver = PipelineCacheSaver::with_fetcher_and_cap(
            path.clone(),
            128,
            || Ok(vec![0xEEu8; 48]),
            |_| {},
        );
        unretained_saver.set_init_info(PipelineCacheInitInfo {
            supplied_bytes: 48,
            post_init_bytes: Some(48),
            driver_retained_data: Some(false),
            replaced_with_empty: false,
        });
        unretained_saver.save_once();
        assert_eq!(fs::read(&path).unwrap(), vec![0xEEu8; 48]);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn saver_dirty_skip_checks_dirty_before_fetch_and_requires_valid_existing_file() {
        let dir = unique_temp_dir("dirty-skip");
        let path = dir.join("vk_cache.bin");
        save_pipeline_cache_atomic_with_cap(&path, &[0x11u8; 32], 128).unwrap();

        // dirty=false + valid existing file + accepted init -> skips without calling fetcher.
        let calls_skip = Arc::new(AtomicUsize::new(0));
        let calls_skip_bg = Arc::clone(&calls_skip);
        let diags_skip = Arc::new(Mutex::new(Vec::<String>::new()));
        let diags_skip_bg = Arc::clone(&diags_skip);
        let mut skip_saver = PipelineCacheSaver::with_fetcher_and_cap(
            path.clone(),
            128,
            move || {
                calls_skip_bg.fetch_add(1, Ordering::Relaxed);
                Ok(vec![0x22u8; 32])
            },
            |_| {},
        );
        skip_saver.set_pipeline_creations(Arc::new(AtomicU64::new(42)));
        skip_saver.set_dirty_fn(|| false);
        skip_saver.set_init_info(PipelineCacheInitInfo {
            supplied_bytes: 32,
            post_init_bytes: Some(32),
            driver_retained_data: Some(true),
            replaced_with_empty: false,
        });
        skip_saver.set_diag_fn(move |msg| diags_skip_bg.lock().unwrap().push(msg.to_string()));
        skip_saver.save_once();
        assert_eq!(calls_skip.load(Ordering::Relaxed), 0);
        assert_eq!(fs::read(&path).unwrap(), vec![0x11u8; 32]);
        assert_eq!(
            diags_skip.lock().unwrap().as_slice(),
            &["[nyxia-app] pipeline_cache save skipped=not_dirty bytes=32"]
        );

        // dirty=true -> fetches and saves even with valid existing file.
        let calls_dirty = Arc::new(AtomicUsize::new(0));
        let calls_dirty_bg = Arc::clone(&calls_dirty);
        let mut dirty_saver = PipelineCacheSaver::with_fetcher_and_cap(
            path.clone(),
            128,
            move || {
                calls_dirty_bg.fetch_add(1, Ordering::Relaxed);
                Ok(vec![0x33u8; 40])
            },
            |_| {},
        );
        dirty_saver.set_pipeline_creations(Arc::new(AtomicU64::new(42)));
        dirty_saver.set_dirty_fn(|| true);
        dirty_saver.set_init_info(PipelineCacheInitInfo {
            supplied_bytes: 32,
            post_init_bytes: Some(32),
            driver_retained_data: Some(true),
            replaced_with_empty: false,
        });
        dirty_saver.save_once();
        assert_eq!(calls_dirty.load(Ordering::Relaxed), 1);
        assert_eq!(fs::read(&path).unwrap(), vec![0x33u8; 40]);

        // dirty=false + missing file -> fetches and saves.
        let missing_path = dir.join("missing.bin");
        let calls_missing = Arc::new(AtomicUsize::new(0));
        let calls_missing_bg = Arc::clone(&calls_missing);
        let mut missing_saver = PipelineCacheSaver::with_fetcher_and_cap(
            missing_path.clone(),
            128,
            move || {
                calls_missing_bg.fetch_add(1, Ordering::Relaxed);
                Ok(vec![0x44u8; 24])
            },
            |_| {},
        );
        missing_saver.set_pipeline_creations(Arc::new(AtomicU64::new(5)));
        missing_saver.set_dirty_fn(|| false);
        missing_saver.save_once();
        assert_eq!(calls_missing.load(Ordering::Relaxed), 1);
        assert_eq!(fs::read(&missing_path).unwrap(), vec![0x44u8; 24]);

        // dirty=false + empty existing file -> fetches and saves.
        let empty_path = dir.join("empty.bin");
        fs::write(&empty_path, b"").unwrap();
        let calls_empty = Arc::new(AtomicUsize::new(0));
        let calls_empty_bg = Arc::clone(&calls_empty);
        let mut empty_saver = PipelineCacheSaver::with_fetcher_and_cap(
            empty_path.clone(),
            128,
            move || {
                calls_empty_bg.fetch_add(1, Ordering::Relaxed);
                Ok(vec![0x55u8; 20])
            },
            |_| {},
        );
        empty_saver.set_pipeline_creations(Arc::new(AtomicU64::new(5)));
        empty_saver.set_dirty_fn(|| false);
        empty_saver.save_once();
        assert_eq!(calls_empty.load(Ordering::Relaxed), 1);
        assert_eq!(fs::read(&empty_path).unwrap(), vec![0x55u8; 20]);

        // dirty=false + replaced_with_empty=true -> fetches and saves over existing file.
        let calls_replaced = Arc::new(AtomicUsize::new(0));
        let calls_replaced_bg = Arc::clone(&calls_replaced);
        let mut replaced_saver = PipelineCacheSaver::with_fetcher_and_cap(
            path.clone(),
            128,
            move || {
                calls_replaced_bg.fetch_add(1, Ordering::Relaxed);
                Ok(vec![0x66u8; 44])
            },
            |_| {},
        );
        replaced_saver.set_pipeline_creations(Arc::new(AtomicU64::new(5)));
        replaced_saver.set_dirty_fn(|| false);
        replaced_saver.set_init_info(PipelineCacheInitInfo {
            supplied_bytes: 40,
            post_init_bytes: Some(16),
            driver_retained_data: None,
            replaced_with_empty: true,
        });
        replaced_saver.save_once();
        assert_eq!(calls_replaced.load(Ordering::Relaxed), 1);
        assert_eq!(fs::read(&path).unwrap(), vec![0x66u8; 44]);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn shader_cache_saver_persists_periodic_checkpoints_and_final_state() {
        let dir = unique_temp_dir("checkpoint");
        let sc_path = dir.join("periodic.spvcache");

        let make_blob = |extra: u32| -> Vec<u8> {
            let words: [u32; 6] = [nyxia_d3d12::SPIRV_MAGIC, 0x0001_0600, 0, 1, 0, extra];
            let mut out = Vec::with_capacity(words.len() * 4);
            for w in words {
                out.extend_from_slice(&w.to_le_bytes());
            }
            out
        };

        let (loaded, load_outcome) = nyxia_d3d12::ShaderCache::load_from_path(&sc_path);
        let cache = Arc::new(loaded);
        let mut saver = ShaderCacheSaver::with_checkpoint_interval(
            sc_path.clone(),
            Arc::clone(&cache),
            load_outcome,
            Duration::from_millis(25),
            |_| {},
        );

        // Insert first entry while saver is alive; checkpoint thread must flush it BEFORE Drop.
        cache
            .get_or_compile_with_root_info(&make_blob(1), ShaderStage::Compute, None)
            .expect("compile blob 1");

        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while !sc_path.exists() && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(
            sc_path.exists(),
            "periodic checkpoint must write before Drop"
        );
        let (mid_loaded, mid_outcome) = nyxia_d3d12::ShaderCache::load_from_path(&sc_path);
        assert_eq!(
            mid_outcome.status,
            nyxia_d3d12::ShaderDiskCacheLoadStatus::Loaded
        );
        assert_eq!(mid_loaded.len(), 1);

        // Summary must retain checkpoint saved state even if final save sees clean cache.
        let deadline_clean = std::time::Instant::now() + Duration::from_secs(2);
        while cache.is_dirty() && std::time::Instant::now() < deadline_clean {
            std::thread::sleep(Duration::from_millis(10));
        }
        saver.save_once();
        let mid_summary = saver.summary();
        assert!(mid_summary.saved);
        assert_eq!(mid_summary.saved_entries, 1);
        drop(saver);

        // Insert second entry into a fresh saver and verify Drop joins thread and writes both.
        let (loaded2, load_outcome2) = nyxia_d3d12::ShaderCache::load_from_path(&sc_path);
        let cache2 = Arc::new(loaded2);
        {
            let _saver2 = ShaderCacheSaver::with_checkpoint_interval(
                sc_path.clone(),
                Arc::clone(&cache2),
                load_outcome2,
                Duration::from_secs(60),
                |_| {},
            );
            cache2
                .get_or_compile_with_root_info(&make_blob(2), ShaderStage::Vertex, None)
                .expect("compile blob 2");
        }
        let (final_loaded, final_outcome) = nyxia_d3d12::ShaderCache::load_from_path(&sc_path);
        assert_eq!(
            final_outcome.status,
            nyxia_d3d12::ShaderDiskCacheLoadStatus::Loaded
        );
        assert_eq!(final_loaded.len(), 2);

        let _ = fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod usage_journal_tests {
    use std::fs;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use nyxia_d3d12::{PipelineUsageKey, UsageLoadStatus, UsageStage};

    use super::*;

    fn unique_temp_dir(label: &str) -> PathBuf {
        static NEXT_ID: AtomicUsize = AtomicUsize::new(0);
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "nyxia-usage-journal-{label}-{}-{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    fn key(byte: u8) -> PipelineUsageKey {
        PipelineUsageKey {
            digest: [byte; 32],
            variant: 0,
        }
    }

    fn journal_with_binds(binds: &[(u8, usize)]) -> Arc<nyxia_d3d12::PipelineUsageJournal> {
        let journal = Arc::new(nyxia_d3d12::PipelineUsageJournal::empty(16));
        for &(byte, count) in binds {
            for _ in 0..count {
                assert!(journal.record_bind(key(byte), UsageStage::Compute));
            }
        }
        journal
    }

    #[test]
    fn usage_path_is_a_sibling_of_the_pipeline_cache_like_the_spvcache() {
        let pc = PathBuf::from("cache/vk_pipeline_cache.bin");
        let usage = resolve_usage_journal_path_with(Some(&pc), false).expect("sibling path");
        assert_eq!(
            usage,
            PathBuf::from("cache/vk_pipeline_cache.bin.pipeline_usage.bin")
        );
        let spv = resolve_shader_cache_path(None, Some(&pc)).expect("spvcache sibling");
        assert_eq!(
            spv.parent(),
            usage.parent(),
            "both live next to the pipeline cache"
        );
        assert_ne!(spv, usage);
        // Independent of an explicit shader-cache override: still the pipeline cache sibling.
        let explicit = PathBuf::from("elsewhere/shaders.spvcache");
        assert_eq!(
            resolve_usage_journal_path_with(Some(&pc), false),
            Some(usage.clone())
        );
        assert_eq!(
            resolve_shader_cache_path(Some(&explicit), Some(&pc)),
            Some(explicit)
        );
        // The GUI path resolver feeds the same sibling for its default pipeline cache path.
        let (gui_pc, _) = resolve_gui_cache_paths(false, Some(pc.clone()), None);
        assert_eq!(
            resolve_usage_journal_path_with(gui_pc.as_deref(), false),
            Some(usage)
        );
    }

    #[test]
    fn usage_path_is_absent_without_a_pipeline_cache_or_when_disabled() {
        let pc = PathBuf::from("cache/vk_pipeline_cache.bin");
        assert_eq!(resolve_usage_journal_path_with(None, false), None);
        assert_eq!(resolve_usage_journal_path_with(Some(&pc), true), None);
    }

    #[test]
    fn load_fails_closed_to_an_empty_journal() {
        let dir = unique_temp_dir("load");
        let missing = dir.join("missing.pipeline_usage.bin");
        let (journal, outcome) = load_usage_journal(&missing);
        assert_eq!(outcome.status, UsageLoadStatus::Missing);
        assert_eq!(journal.loaded_entries(), 0);
        assert!(format_usage_journal_load_diagnostic(outcome).contains("status=missing"));

        let corrupt = dir.join("corrupt.pipeline_usage.bin");
        fs::write(&corrupt, vec![0xAB; 4096]).unwrap();
        let (journal, outcome) = load_usage_journal(&corrupt);
        assert_eq!(outcome.status, UsageLoadStatus::Corrupt);
        assert_eq!(journal.loaded_entries(), 0);
        let diag = format_usage_journal_load_diagnostic(outcome);
        assert!(diag.contains("status=corrupt") && diag.contains("entries=0"));
        assert!(
            !diag.contains(dir.to_str().unwrap()),
            "diagnostics carry no paths"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn checkpoint_writes_atomically_only_when_dirty_and_round_trips() {
        let dir = unique_temp_dir("checkpoint");
        let path = dir.join("vk.bin.pipeline_usage.bin");
        let journal = journal_with_binds(&[(1, 3), (2, 1)]);

        assert!(
            checkpoint_usage_journal(&path, &journal).unwrap(),
            "dirty: written"
        );
        assert!(
            !checkpoint_usage_journal(&path, &journal).unwrap(),
            "clean: skipped"
        );
        assert!(
            fs::read_dir(&dir).unwrap().all(|e| !e
                .unwrap()
                .file_name()
                .to_string_lossy()
                .contains(".tmp-")),
            "no temp file left behind"
        );

        let (loaded, outcome) = load_usage_journal(&path);
        assert_eq!(outcome.status, UsageLoadStatus::Loaded);
        assert_eq!(outcome.entries, 2);
        assert_eq!(loaded.session(), journal.session() + 1);
        let file = nyxia_d3d12::decode_usage_file(&fs::read(&path).unwrap()).unwrap();
        assert_eq!(file.session, journal.session());
        let counts: Vec<(u8, u64)> = file
            .entries
            .iter()
            .map(|e| (e.key.digest[0], e.bind_count))
            .collect();
        assert_eq!(
            counts,
            vec![(1, 3), (2, 1)],
            "earliest first bind ranks first"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn failed_checkpoint_keeps_the_journal_dirty_for_retry() {
        let dir = unique_temp_dir("failed");
        // A directory squatting on the target makes the atomic rename fail.
        let blocked = dir.join("blocked.pipeline_usage.bin");
        fs::create_dir_all(&blocked).unwrap();
        let journal = journal_with_binds(&[(1, 1)]);
        assert!(checkpoint_usage_journal(&blocked, &journal).is_err());
        assert!(journal.is_dirty(), "a failed save must be retried");
        let ok = dir.join("ok.pipeline_usage.bin");
        assert!(checkpoint_usage_journal(&ok, &journal).unwrap());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn saver_persists_once_on_teardown_and_on_drop() {
        let dir = unique_temp_dir("saver");
        let path = dir.join("a.pipeline_usage.bin");
        let journal = journal_with_binds(&[(7, 2)]);
        let mut saver = UsageJournalSaver::with_checkpoint_interval(
            path.clone(),
            Arc::clone(&journal),
            Duration::from_secs(3600),
            |_| {},
        );
        saver.save_once();
        assert!(path.is_file());
        let first = fs::read(&path).unwrap();
        // Idempotent: a second teardown neither rewrites nor panics.
        journal.record_bind(key(7), UsageStage::Compute);
        saver.save_once();
        assert_eq!(fs::read(&path).unwrap(), first);
        drop(saver);

        // Dropping a saver with unsaved binds persists them.
        let path2 = dir.join("b.pipeline_usage.bin");
        let journal2 = journal_with_binds(&[(9, 1)]);
        drop(UsageJournalSaver::with_checkpoint_interval(
            path2.clone(),
            journal2,
            Duration::from_secs(3600),
            |_| {},
        ));
        assert!(path2.is_file());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn saver_warns_without_failing_when_the_save_fails() {
        let dir = unique_temp_dir("warn");
        let blocked = dir.join("blocked.pipeline_usage.bin");
        fs::create_dir_all(&blocked).unwrap();
        let journal = journal_with_binds(&[(1, 1)]);
        let warnings = Arc::new(Mutex::new(Vec::<String>::new()));
        let sink = Arc::clone(&warnings);
        let mut saver = UsageJournalSaver::with_checkpoint_interval(
            blocked,
            journal,
            Duration::from_secs(3600),
            move |msg| sink.lock().unwrap().push(msg.to_string()),
        );
        saver.save_once();
        assert_eq!(warnings.lock().unwrap().len(), 1);
        assert!(!warnings.lock().unwrap()[0].contains(dir.to_str().unwrap()));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn periodic_checkpoint_writes_only_when_dirty() {
        let dir = unique_temp_dir("periodic");
        let path = dir.join("p.pipeline_usage.bin");
        let journal = journal_with_binds(&[(3, 1)]);
        let saver = UsageJournalSaver::with_checkpoint_interval(
            path.clone(),
            Arc::clone(&journal),
            Duration::from_millis(20),
            |_| {},
        );
        let deadline = std::time::Instant::now() + Duration::from_secs(20);
        while !path.is_file() && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(
            path.is_file(),
            "background checkpoint wrote the dirty journal"
        );
        let written = fs::metadata(&path).unwrap().modified().unwrap();
        // Clean journal: later ticks leave the file untouched.
        std::thread::sleep(Duration::from_millis(150));
        assert_eq!(fs::metadata(&path).unwrap().modified().unwrap(), written);
        assert!(!journal.is_dirty());
        drop(saver);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn cache_saver_slots_flush_persists_the_usage_journal() {
        let dir = unique_temp_dir("slots");
        let path = dir.join("s.pipeline_usage.bin");
        let journal = journal_with_binds(&[(5, 4)]);
        let slots = crate::runtime::CacheSaverSlots::new();
        slots.set_usage(UsageJournalSaver::with_checkpoint_interval(
            path.clone(),
            journal,
            Duration::from_secs(3600),
            |_| {},
        ));
        assert!(
            slots.is_empty(),
            "the usage saver needs no GPU resource release"
        );
        assert!(slots.flush_and_wait(None, Duration::from_secs(20)));
        assert!(path.is_file());
        let _ = fs::remove_dir_all(&dir);
    }
}
