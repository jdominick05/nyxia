use std::ffi::{OsStr, OsString};
use std::fs::{self, OpenOptions};
use std::io::Write as _;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};

use super::probe::BootProbeSummary;
use super::render::render_boot_summary_json;

/// Maximum number of same-directory temp sibling names tried before giving up on collisions.
pub(super) const MAX_TEMP_ATTEMPTS: u32 = 32;

/// Return `true` when `path` ends with a literal `/` or `\` separator byte.
///
/// Rust's `Path::file_name()` strips trailing separators, so callers validating output file paths
/// should also reject trailing separators explicitly.
pub(crate) fn ends_with_path_separator(path: &Path) -> bool {
    path.as_os_str()
        .as_encoded_bytes()
        .last()
        .is_some_and(|&byte| byte == b'/' || byte == b'\\')
}

pub(super) fn temp_sibling_path(path: &Path, file_name: &OsStr, attempt: u32) -> PathBuf {
    let mut tmp_name = OsString::from(".");
    tmp_name.push(file_name);
    if attempt == 0 {
        tmp_name.push(format!(".tmp-{}", std::process::id()));
    } else {
        tmp_name.push(format!(".tmp-{}-{}", std::process::id(), attempt));
    }
    path.with_file_name(tmp_name)
}

/// Exclusively create a fresh temp sibling without following or overwriting existing files/symlinks.
fn open_unique_temp(
    path: &Path,
    file_name: &OsStr,
    flag_name: &str,
) -> Result<(fs::File, PathBuf)> {
    for attempt in 0..MAX_TEMP_ATTEMPTS {
        let tmp_path = temp_sibling_path(path, file_name, attempt);
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)
        {
            Ok(file) => return Ok((file, tmp_path)),
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(err) => {
                return Err(err).with_context(|| {
                    format!("create {flag_name} temp file '{}'", tmp_path.display())
                });
            }
        }
    }
    bail!(
        "could not create a unique {flag_name} temp file next to '{}' after {MAX_TEMP_ATTEMPTS} attempts",
        path.display()
    )
}

/// Atomically write `bytes` to `path` via a same-directory temp sibling and rename.
///
/// Validates that `path` names a file (not empty, no trailing separator, non-empty `file_name`,
/// and not an existing directory), creates missing non-empty parent directories, exclusively
/// creates a unique temp sibling (`create_new`), optionally calls `sync_all`, verifies the temp
/// file length matches `bytes.len()` before renaming, and removes the temp file best-effort on
/// any failure.
pub(crate) fn write_bytes_atomic(
    path: &Path,
    bytes: &[u8],
    flag_name: &str,
    sync_before_rename: bool,
) -> Result<()> {
    if path.as_os_str().is_empty() || ends_with_path_separator(path) {
        bail!("{flag_name} path must name a file");
    }
    let Some(file_name) = path.file_name().filter(|name| !name.is_empty()) else {
        bail!("{flag_name} path must name a file");
    };
    if matches!(fs::metadata(path), Ok(meta) if meta.is_dir()) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::IsADirectory,
            "destination path is a directory",
        ))
        .with_context(|| format!("{flag_name} path '{}' is a directory", path.display()));
    }
    let parent = path.parent();
    if let Some(parent) = parent
        && !parent.as_os_str().is_empty()
        && !parent.exists()
    {
        fs::create_dir_all(parent).with_context(|| {
            format!(
                "create parent directory for {flag_name} '{}'",
                path.display()
            )
        })?;
    }
    let (mut tmp_file, tmp_path) = open_unique_temp(path, file_name, flag_name)?;
    if let Err(err) = tmp_file.write_all(bytes) {
        drop(tmp_file);
        let _ = fs::remove_file(&tmp_path);
        return Err(err)
            .with_context(|| format!("write {flag_name} temp file '{}'", tmp_path.display()));
    }
    if sync_before_rename && let Err(err) = tmp_file.sync_all() {
        drop(tmp_file);
        let _ = fs::remove_file(&tmp_path);
        return Err(err)
            .with_context(|| format!("sync {flag_name} temp file '{}'", tmp_path.display()));
    }
    let expected_len = bytes.len() as u64;
    let actual_len = match tmp_file.metadata() {
        Ok(meta) => meta.len(),
        Err(err) => {
            drop(tmp_file);
            let _ = fs::remove_file(&tmp_path);
            return Err(err)
                .with_context(|| format!("stat {flag_name} temp file '{}'", tmp_path.display()));
        }
    };
    if actual_len != expected_len {
        drop(tmp_file);
        let _ = fs::remove_file(&tmp_path);
        return Err(std::io::Error::new(
            std::io::ErrorKind::WriteZero,
            format!("size mismatch (expected {expected_len}, got {actual_len})"),
        ))
        .with_context(|| format!("verify {flag_name} temp file '{}'", tmp_path.display()));
    }
    drop(tmp_file);
    if let Err(err) = fs::rename(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(err).with_context(|| {
            format!(
                "rename {flag_name} temp file '{}' to '{}'",
                tmp_path.display(),
                path.display()
            )
        });
    }
    Ok(())
}

/// Atomically write the summary JSON to `path` (creating non-empty parent directories).
///
/// Serializes pretty JSON with a trailing newline, exclusively creates a same-directory temp
/// sibling (`create_new`, bounded collision suffixes) and renames it into place; on any failure
/// the temp file is removed best-effort.
pub(crate) fn write_summary_json(path: &Path, summary: &BootProbeSummary) -> Result<()> {
    let json = render_boot_summary_json(summary)?;
    write_bytes_atomic(path, json.as_bytes(), "--probe-summary-json", false)
}
