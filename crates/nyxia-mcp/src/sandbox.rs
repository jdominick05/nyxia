//! Read-only path confinement inside the configured `--runs` directory.
//!
//! Every run name, file path, and symlink target is canonicalized and verified
//! to remain inside the canonical runs root. No write operations exist here.

use std::fs;
use std::io::ErrorKind;
use std::path::{Component, Path, PathBuf};

use thiserror::Error;

/// Failure returned when resolving a run or file path inside the runs root.
#[derive(Debug, Error)]
pub enum SandboxError {
    /// The configured `--runs` directory does not exist or is not a directory.
    #[error("runs root is not an accessible directory")]
    InvalidRoot,

    /// The supplied run identifier or relative path is empty or malformed.
    #[error("invalid path: {0}")]
    InvalidPath(&'static str),

    /// The resolved path escapes the allowed runs directory (via `..`, absolute
    /// path, drive prefix, alternate data stream, or symbolic link).
    #[error("path escapes the runs directory")]
    EscapesRoot,

    /// The requested run or file does not exist inside the runs directory.
    #[error("path not found inside runs directory")]
    NotFound,

    /// The requested path exists but does not have the expected file/directory kind.
    #[error("unexpected path kind: {0}")]
    WrongKind(&'static str),

    /// An unexpected filesystem I/O error occurred while resolving the path.
    #[error("could not access path inside runs directory")]
    Io,
}

/// Canonical handle to the root folder passed via `--runs`.
#[derive(Debug, Clone)]
pub struct RunsRoot {
    canon: PathBuf,
}

/// One discovered run subfolder inside [`RunsRoot`].
#[derive(Debug, Clone)]
pub struct RunEntry {
    /// Directory name relative to the runs root.
    pub name: String,
    /// Canonical path to the run directory (guaranteed inside `RunsRoot`).
    pub path: PathBuf,
}

impl RunsRoot {
    /// Open and canonicalize an existing runs directory.
    pub fn open(dir: &Path) -> Result<Self, SandboxError> {
        let canon = fs::canonicalize(dir).map_err(|_| SandboxError::InvalidRoot)?;
        if !canon.is_dir() {
            return Err(SandboxError::InvalidRoot);
        }
        Ok(Self { canon })
    }

    /// Return the canonical path of the runs root.
    #[must_use]
    pub fn root_path(&self) -> &Path {
        &self.canon
    }

    /// List direct child run directories inside the runs root, ignoring any
    /// entry whose canonical path escapes the root or is not a directory.
    pub fn list_runs(&self) -> Result<Vec<RunEntry>, SandboxError> {
        let entries = fs::read_dir(&self.canon).map_err(|_| SandboxError::Io)?;
        let mut out = Vec::new();
        for entry in entries.flatten() {
            let Ok(name) = entry.file_name().into_string() else {
                continue;
            };
            if name.is_empty() || name == "." || name == ".." || name.contains(':') {
                continue;
            }
            let Ok(canon) = fs::canonicalize(entry.path()) else {
                continue;
            };
            if !canon.is_dir() || canon == self.canon || !canon.starts_with(&self.canon) {
                continue;
            }
            out.push(RunEntry { name, path: canon });
        }
        out.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(out)
    }

    /// Resolve a direct child run directory name and ensure it stays inside
    /// the runs root (even across symlinks or junctions).
    pub fn resolve_run_dir(&self, run: &str) -> Result<PathBuf, SandboxError> {
        if run.is_empty() {
            return Err(SandboxError::InvalidPath("run name must not be empty"));
        }
        if run.bytes().any(|b| b == 0) {
            return Err(SandboxError::InvalidPath("run name contains NUL byte"));
        }
        if run == "." || run == ".." || run.contains('/') || run.contains('\\') || run.contains(':')
        {
            return Err(SandboxError::EscapesRoot);
        }
        let candidate = self.canon.join(run);
        let canon = canonicalize_checked(&self.canon, &candidate)?;
        if canon == self.canon {
            return Err(SandboxError::EscapesRoot);
        }
        if !canon.is_dir() {
            return Err(SandboxError::WrongKind("expected a run directory"));
        }
        Ok(canon)
    }

    /// Resolve an arbitrary relative path (file or directory) that must stay
    /// inside the runs root.
    pub fn resolve_file_in_root(&self, rel: &str) -> Result<PathBuf, SandboxError> {
        resolve_relative_file(&self.canon, &self.canon, rel)
    }

    /// Resolve a relative file path inside a specific run directory, verifying
    /// containment inside both the run directory and the runs root.
    pub fn resolve_file_in_run(&self, run_dir: &Path, rel: &str) -> Result<PathBuf, SandboxError> {
        if !run_dir.starts_with(&self.canon) || run_dir == self.canon {
            return Err(SandboxError::EscapesRoot);
        }
        resolve_relative_file(&self.canon, run_dir, rel)
    }

    /// Resolve an optional fixed artifact directly inside `run_dir` (such as
    /// `stderr.log`, `summary.json`, or `mem.csv`). Returns `Ok(None)` if the
    /// file does not exist, and `Err(SandboxError::EscapesRoot)` if a symlink
    /// points outside `run_dir` or the runs root.
    pub fn resolve_optional_run_file(
        &self,
        run_dir: &Path,
        file_name: &str,
    ) -> Result<Option<PathBuf>, SandboxError> {
        match self.resolve_file_in_run(run_dir, file_name) {
            Ok(path) => Ok(Some(path)),
            Err(SandboxError::NotFound) => Ok(None),
            Err(err) => Err(err),
        }
    }

    /// Convert a canonical path inside `base` to a slash-separated relative
    /// display path so raw host paths are never exposed in responses.
    #[must_use]
    pub fn relative_display(base: &Path, target: &Path) -> Option<String> {
        let rel = target.strip_prefix(base).ok()?;
        let parts: Vec<String> = rel
            .components()
            .filter_map(|c| match c {
                Component::Normal(s) => Some(s.to_string_lossy().into_owned()),
                _ => None,
            })
            .collect();
        (!parts.is_empty()).then(|| parts.join("/"))
    }
}

/// Normalize a relative path lexically under `base`, refusing absolute paths,
/// NUL bytes, Windows alternate data streams (`:`), and any `..` traversal
/// above `base`, then canonicalize and confirm containment inside both `root`
/// and `base`.
fn resolve_relative_file(root: &Path, base: &Path, rel: &str) -> Result<PathBuf, SandboxError> {
    if rel.is_empty() {
        return Err(SandboxError::InvalidPath("path must not be empty"));
    }
    if rel.bytes().any(|b| b == 0) {
        return Err(SandboxError::InvalidPath("path contains NUL byte"));
    }
    let normalized = normalize_relative(rel)?;
    if normalized.as_os_str().is_empty() {
        return Err(SandboxError::InvalidPath("path must name a file"));
    }
    let candidate = base.join(&normalized);
    let canon = canonicalize_checked(base, &candidate)?;
    if !canon.starts_with(root) || !canon.starts_with(base) {
        return Err(SandboxError::EscapesRoot);
    }
    if !canon.is_file() {
        return Err(SandboxError::WrongKind("expected a regular file"));
    }
    Ok(canon)
}

/// Lexically validate and normalize a relative path. Backslashes are treated
/// identically to forward slashes on every platform so Windows-style traversal
/// like `..\secret` is rejected everywhere.
fn normalize_relative(rel: &str) -> Result<PathBuf, SandboxError> {
    if rel.starts_with('/') || rel.starts_with('\\') {
        return Err(SandboxError::EscapesRoot);
    }
    // Check both raw segments (splitting on `/` and `\`) and `Path::components`
    // so drive letters, UNC prefixes, ADS (`file:stream`), and `..` escapes are
    // caught identically on Windows, Linux, and macOS.
    let mut stack: Vec<&str> = Vec::new();
    for segment in rel.split(['/', '\\']) {
        if segment.is_empty() || segment == "." {
            continue;
        }
        if segment.contains(':') {
            return Err(SandboxError::EscapesRoot);
        }
        if segment == ".." {
            if stack.pop().is_none() {
                return Err(SandboxError::EscapesRoot);
            }
            continue;
        }
        stack.push(segment);
    }
    let mut out = PathBuf::new();
    for part in stack {
        out.push(part);
    }
    for comp in out.components() {
        match comp {
            Component::Normal(_) => {}
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(SandboxError::EscapesRoot);
            }
        }
    }
    Ok(out)
}

/// Canonicalize `candidate` and verify it remains within `allowed_base`.
///
/// When `canonicalize` fails with `NotFound`, also inspects `symlink_metadata`
/// on `candidate` and its ancestors up to `allowed_base` so a dangling symlink
/// pointing outside `allowed_base` is reported as `EscapesRoot` rather than
/// silently treated as missing.
fn canonicalize_checked(allowed_base: &Path, candidate: &Path) -> Result<PathBuf, SandboxError> {
    match fs::canonicalize(candidate) {
        Ok(canon) => {
            if !canon.starts_with(allowed_base) {
                return Err(SandboxError::EscapesRoot);
            }
            Ok(canon)
        }
        Err(err) if err.kind() == ErrorKind::NotFound => {
            // Check whether a dangling symlink at `candidate` or an intermediate
            // directory escapes `allowed_base`.
            let mut cur = candidate;
            loop {
                if let Ok(meta) = fs::symlink_metadata(cur)
                    && meta.file_type().is_symlink()
                    && let Ok(target) = fs::read_link(cur)
                {
                    let resolved = if target.is_absolute() {
                        target
                    } else {
                        cur.parent().unwrap_or(allowed_base).join(target)
                    };
                    if let Ok(canon_target) = fs::canonicalize(&resolved) {
                        if !canon_target.starts_with(allowed_base) {
                            return Err(SandboxError::EscapesRoot);
                        }
                    } else if resolved.is_absolute() && !resolved.starts_with(allowed_base) {
                        return Err(SandboxError::EscapesRoot);
                    } else if resolved
                        .components()
                        .any(|c| matches!(c, Component::ParentDir))
                    {
                        return Err(SandboxError::EscapesRoot);
                    }
                }
                if cur == allowed_base {
                    break;
                }
                let Some(parent) = cur.parent() else {
                    break;
                };
                cur = parent;
            }
            Err(SandboxError::NotFound)
        }
        Err(err) if err.kind() == ErrorKind::PermissionDenied => Err(SandboxError::EscapesRoot),
        Err(_) => Err(SandboxError::Io),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn unique_dir(label: &str) -> PathBuf {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "nyxia-mcp-sandbox-{label}-{}-{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn rejects_parent_traversal_and_absolute_paths() {
        let base = unique_dir("traversal");
        let runs_dir = base.join("runs");
        let run1 = runs_dir.join("run1");
        fs::create_dir_all(&run1).unwrap();
        fs::write(base.join("outside.txt"), b"secret").unwrap();
        fs::write(run1.join("stderr.log"), b"ok\n").unwrap();

        let root = RunsRoot::open(&runs_dir).unwrap();
        assert!(matches!(
            root.resolve_run_dir("../outside"),
            Err(SandboxError::EscapesRoot)
        ));
        assert!(matches!(
            root.resolve_run_dir(".."),
            Err(SandboxError::EscapesRoot)
        ));
        assert!(matches!(
            root.resolve_file_in_root("../outside.txt"),
            Err(SandboxError::EscapesRoot)
        ));
        assert!(matches!(
            root.resolve_file_in_root("run1/../../outside.txt"),
            Err(SandboxError::EscapesRoot)
        ));
        assert!(matches!(
            root.resolve_file_in_root("run1\\..\\..\\outside.txt"),
            Err(SandboxError::EscapesRoot)
        ));
        assert!(matches!(
            root.resolve_file_in_root("/etc/passwd"),
            Err(SandboxError::EscapesRoot)
        ));
        assert!(matches!(
            root.resolve_file_in_root("run1/stderr.log:ads"),
            Err(SandboxError::EscapesRoot)
        ));

        let run_dir = root.resolve_run_dir("run1").unwrap();
        assert!(matches!(
            root.resolve_file_in_run(&run_dir, "../run1/stderr.log"),
            Err(SandboxError::EscapesRoot)
        ));
        assert!(root.resolve_file_in_run(&run_dir, "stderr.log").is_ok());
        assert!(root.resolve_file_in_root("run1/./stderr.log").is_ok());

        let _ = fs::remove_dir_all(&base);
    }
}
