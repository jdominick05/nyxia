//! Persistent Vulkan `VkPipelineCache` loading, atomic saving, and teardown guard helper.

use std::ffi::OsString;
use std::fs::File;
use std::io::{ErrorKind, Read as _};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::Result;
use gantry_host::vkhost::VkHost;
use gantry_host_api::GpuResult;

use crate::boot_summary::write_bytes_atomic;

/// Maximum serialized `VkPipelineCache` size accepted on load and save (1 GiB).
pub(crate) const MAX_PIPELINE_CACHE_BYTES: usize = 1024 * 1024 * 1024;

/// Environment variable overriding (or disabling) the default GUI pipeline cache path.
pub(crate) const PIPELINE_CACHE_ENV: &str = "NYXIA_PIPELINE_CACHE";

/// File name used under the platform user cache directory for GUI sessions.
const CACHE_SUBDIR: &str = "nyxia";
const CACHE_FILE_NAME: &str = "vk_pipeline_cache.bin";

type PipelineCacheFetchFn = Box<dyn FnOnce() -> GpuResult<Vec<u8>> + Send>;
type PipelineCacheWarnFn = Box<dyn FnMut(&str) + Send>;

/// Load serialized `VkPipelineCache` bytes from `path`, capped at [`MAX_PIPELINE_CACHE_BYTES`].
///
/// - If `path` does not exist, returns `Ok(Vec::new())` silently.
/// - On I/O, directory, or oversize errors, returns a privacy-safe warning string without raw
///   host paths so callers can warn and fall back cleanly to an empty cache.
pub(crate) fn load_pipeline_cache_bytes(path: &Path) -> std::result::Result<Vec<u8>, String> {
    load_pipeline_cache_bytes_with_cap(path, MAX_PIPELINE_CACHE_BYTES)
}

fn load_pipeline_cache_bytes_with_cap(
    path: &Path,
    max_bytes: usize,
) -> std::result::Result<Vec<u8>, String> {
    if path.as_os_str().is_empty() {
        return Err("pipeline cache path is invalid; starting empty".to_string());
    }
    let pre_meta = match std::fs::metadata(path) {
        Ok(meta) => meta,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(Vec::new()),
        Err(_) => return Err("failed to open pipeline cache; starting empty".to_string()),
    };
    if pre_meta.is_dir() {
        return Err("pipeline cache path is a directory; starting empty".to_string());
    }
    let max_u64 = max_bytes as u64;
    if pre_meta.len() > max_u64 {
        return Err(oversize_warning(max_bytes));
    }
    let file = match File::open(path) {
        Ok(file) => file,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(Vec::new()),
        Err(_) => return Err("failed to open pipeline cache; starting empty".to_string()),
    };
    let meta = match file.metadata() {
        Ok(meta) => meta,
        Err(_) => return Err("failed to stat pipeline cache; starting empty".to_string()),
    };
    if meta.is_dir() {
        return Err("pipeline cache path is a directory; starting empty".to_string());
    }
    if meta.len() > max_u64 {
        return Err(oversize_warning(max_bytes));
    }
    let read_cap = max_u64.saturating_add(1);
    let mut bytes = Vec::new();
    if file.take(read_cap).read_to_end(&mut bytes).is_err() {
        return Err("failed to read pipeline cache; starting empty".to_string());
    }
    if bytes.len() > max_bytes {
        return Err(oversize_warning(max_bytes));
    }
    Ok(bytes)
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
    fetch_fn: Option<PipelineCacheFetchFn>,
    warn_fn: PipelineCacheWarnFn,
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
        Self {
            path,
            max_bytes: MAX_PIPELINE_CACHE_BYTES,
            fetch_fn: Some(Box::new(move || vk_host.pipeline_cache_data())),
            warn_fn: Box::new(warn),
        }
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
            fetch_fn: Some(Box::new(fetch)),
            warn_fn: Box::new(warn),
        }
    }

    /// Persist the cache at most once, releasing the captured `Arc<VkHost>` immediately after.
    ///
    /// Never panics or propagates errors; failures emit a privacy-safe warning via the configured
    /// callback.
    pub(crate) fn save_once(&mut self) {
        let Some(fetch) = self.fetch_fn.take() else {
            return;
        };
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
        let save_res = if self.max_bytes == MAX_PIPELINE_CACHE_BYTES {
            save_pipeline_cache_atomic(&self.path, &bytes)
        } else {
            save_pipeline_cache_atomic_with_cap(&self.path, &bytes, self.max_bytes)
        };
        if save_res.is_err() {
            (self.warn_fn)("failed to save pipeline cache");
        }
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
    fn pipeline_cache_cap_is_one_gib() {
        assert_eq!(MAX_PIPELINE_CACHE_BYTES, 1024 * 1024 * 1024);
        assert_eq!(
            oversize_warning(MAX_PIPELINE_CACHE_BYTES),
            "pipeline cache exceeds 1 GiB limit; starting empty"
        );
        assert_eq!(
            oversize_save_warning(MAX_PIPELINE_CACHE_BYTES),
            "pipeline cache exceeds 1 GiB limit; skipping save"
        );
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

        let entries: Vec<_> = fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(entries, vec!["vk_cache.bin"]);

        let _ = fs::remove_dir_all(&dir);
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
}
