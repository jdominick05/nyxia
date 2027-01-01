//! Guest virtual filesystem path translation, writable console drive sandboxing,
//! and file I/O methods on [`KernelContext`].

use std::fs::{self, Metadata, OpenOptions};
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use nyxia_vfs::{VfsError, normalize_path};

use crate::error::{HleError, HleResult};
use crate::handles::{FileBacking, FileHandleState, HleHandle, INVALID_HANDLE_VALUE};

use super::{
    CREATE_ALWAYS, CREATE_NEW, ERROR_ACCESS_DENIED, ERROR_ALREADY_EXISTS, ERROR_DIR_NOT_EMPTY,
    ERROR_DIRECTORY, ERROR_FILE_EXISTS, ERROR_FILE_NOT_FOUND, ERROR_HANDLE_EOF,
    ERROR_INVALID_HANDLE, ERROR_INVALID_PARAMETER, ERROR_NEGATIVE_SEEK, ERROR_PATH_NOT_FOUND,
    ERROR_SUCCESS, FILE_BEGIN, FILE_CURRENT, FILE_END, GENERIC_READ, GENERIC_WRITE, KernelContext,
    OPEN_ALWAYS, OPEN_EXISTING, TRUNCATE_EXISTING, set_last_error,
};

const GENERIC_ALL: u32 = 0x1000_0000;
const FILE_READ_DATA: u32 = 0x0000_0001;
const FILE_WRITE_DATA: u32 = 0x0000_0002;
const FILE_APPEND_DATA: u32 = 0x0000_0004;

/// Sandboxed host-backed writable console virtual drives.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum ConsoleDrive {
    /// `settings:` -> `<storage_root>/settings/`
    Settings,
    /// `t:` -> `<storage_root>/temp/`
    Temp,
    /// `p:` and `pls:` -> `<storage_root>/pls/`
    Pls,
}

impl ConsoleDrive {
    pub(crate) const fn dir_name(self) -> &'static str {
        match self {
            Self::Settings => "settings",
            Self::Temp => "temp",
            Self::Pls => "pls",
        }
    }
}

/// Parsed route for a guest Win32 path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum GuestPathRoute {
    /// Path targets a writable console virtual drive (`settings:`, `t:`, `p:`, `pls:`).
    /// `rel` is normalized forward-slash relative path (`""` for bare drive root).
    Writable { drive: ConsoleDrive, rel: String },
    /// Path targets the read-only [`nyxia_vfs::TitleVfs`].
    TitleVfs,
}

/// Host directory backing the writable console virtual drives for one [`KernelContext`].
#[derive(Debug)]
pub(crate) struct StorageRoot {
    root: Option<PathBuf>,
    ephemeral: bool,
}

impl StorageRoot {
    pub(crate) fn ephemeral() -> Self {
        Self {
            root: create_ephemeral_storage_root(),
            ephemeral: true,
        }
    }

    pub(crate) fn persistent(root: PathBuf) -> Self {
        Self {
            root: Some(root),
            ephemeral: false,
        }
    }

    pub(crate) fn root(&self) -> Option<&Path> {
        self.root.as_deref()
    }
}

impl Drop for StorageRoot {
    fn drop(&mut self) {
        if self.ephemeral
            && let Some(ref dir) = self.root
        {
            let _ = fs::remove_dir_all(dir);
        }
    }
}

fn create_ephemeral_storage_root() -> Option<PathBuf> {
    static COUNTER: AtomicU64 = AtomicU64::new(1);
    let base = std::env::temp_dir();
    let pid = std::process::id();
    for _ in 0..64 {
        let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = base.join(format!("nyxia-hle-storage-{pid}-{seq}"));
        match fs::create_dir(&dir) {
            Ok(()) => return Some(dir),
            Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
            Err(_) => return None,
        }
    }
    None
}

fn strip_device_prefix(trimmed: &str) -> Result<&str, u32> {
    if let Some(rest) = trimmed
        .strip_prefix(r"\\?\")
        .or_else(|| trimmed.strip_prefix(r"\\.\"))
    {
        if rest
            .as_bytes()
            .get(..3)
            .is_some_and(|b| b.eq_ignore_ascii_case(b"unc"))
            && rest
                .as_bytes()
                .get(3)
                .is_some_and(|&b| b == b'\\' || b == b'/')
        {
            return Err(ERROR_INVALID_PARAMETER);
        }
        Ok(rest)
    } else if trimmed.starts_with(r"\\") || trimmed.starts_with("//") {
        Err(ERROR_INVALID_PARAMETER)
    } else {
        Ok(trimmed)
    }
}

fn split_console_drive(path: &str) -> Option<(ConsoleDrive, &str)> {
    let colon = path.find(':')?;
    let label = &path[..colon];
    if label.is_empty() || label.bytes().any(|b| b == b'/' || b == b'\\') {
        return None;
    }
    let drive = if label.eq_ignore_ascii_case("settings") {
        ConsoleDrive::Settings
    } else if label.eq_ignore_ascii_case("t") {
        ConsoleDrive::Temp
    } else if label.eq_ignore_ascii_case("p") || label.eq_ignore_ascii_case("pls") {
        ConsoleDrive::Pls
    } else {
        return None;
    };
    Some((drive, &path[colon + 1..]))
}

/// Parse a guest Win32 path to determine whether it routes to a sandboxed writable console
/// drive (`settings:`, `t:`, `p:`, `pls:`) or falls through to read-only [`nyxia_vfs::TitleVfs`].
///
/// Rejects NUL bytes, empty strings, UNC paths, `..` traversal, double leading slashes after
/// a writable drive colon, and embedded colons (such as `settings:\C:\foo` or alternate data
/// streams) with a Win32 error code.
pub(crate) fn parse_guest_path_route(raw: &str) -> Result<GuestPathRoute, u32> {
    if raw.contains('\0') {
        return Err(ERROR_INVALID_PARAMETER);
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(ERROR_INVALID_PARAMETER);
    }

    let without_device_prefix = strip_device_prefix(trimmed)?;
    let Some((drive, after_colon)) = split_console_drive(without_device_prefix) else {
        return Ok(GuestPathRoute::TitleVfs);
    };

    // Reject UNC-like double leading slash immediately after a writable drive colon
    // (e.g. `settings:\\server\share` or `t://server/share`).
    if after_colon.starts_with(r"\\") || after_colon.starts_with("//") {
        return Err(ERROR_INVALID_PARAMETER);
    }

    let rel_input = after_colon.trim_start_matches(['\\', '/']);
    let norm = normalize_path(rel_input).map_err(|_| ERROR_INVALID_PARAMETER)?;
    if !norm.is_empty() && norm.split('/').any(|seg| seg.contains(':')) {
        return Err(ERROR_INVALID_PARAMETER);
    }

    Ok(GuestPathRoute::Writable { drive, rel: norm })
}

/// Return `true` when `meta` represents a symlink or Windows reparse point.
pub(crate) fn is_symlink_or_reparse(meta: &Metadata) -> bool {
    if meta.file_type().is_symlink() {
        return true;
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0000_0400;
        if (meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0 {
            return true;
        }
    }
    false
}

/// Map a [`std::io::Error`] from host filesystem operations to a Win32 error code.
pub(crate) fn io_err_to_win32(err: &std::io::Error, target_path: Option<&Path>) -> u32 {
    match err.kind() {
        ErrorKind::NotFound => {
            if let Some(p) = target_path
                && let Some(parent) = p.parent()
                && !parent.exists()
            {
                return ERROR_PATH_NOT_FOUND;
            }
            ERROR_FILE_NOT_FOUND
        }
        ErrorKind::PermissionDenied => ERROR_ACCESS_DENIED,
        ErrorKind::AlreadyExists => ERROR_ALREADY_EXISTS,
        ErrorKind::DirectoryNotEmpty => ERROR_DIR_NOT_EMPTY,
        ErrorKind::NotADirectory => ERROR_DIRECTORY,
        ErrorKind::IsADirectory => ERROR_ACCESS_DENIED,
        ErrorKind::InvalidInput => ERROR_INVALID_PARAMETER,
        _ => {
            #[cfg(windows)]
            if let Some(raw) = err.raw_os_error() {
                if raw == ERROR_DIR_NOT_EMPTY as i32
                    || raw == ERROR_PATH_NOT_FOUND as i32
                    || raw == ERROR_FILE_NOT_FOUND as i32
                    || raw == ERROR_ACCESS_DENIED as i32
                    || raw == ERROR_FILE_EXISTS as i32
                    || raw == ERROR_ALREADY_EXISTS as i32
                    || raw == ERROR_DIRECTORY as i32
                {
                    return raw as u32;
                }
            }
            #[cfg(unix)]
            if let Some(raw) = err.raw_os_error() {
                if raw == 39 || raw == 66 {
                    // ENOTEMPTY on Linux (39) and macOS/BSD (66).
                    return ERROR_DIR_NOT_EMPTY;
                }
            }
            ERROR_ACCESS_DENIED
        }
    }
}

/// Return `ERROR_FILE_NOT_FOUND` if `path`'s parent directory exists, else `ERROR_PATH_NOT_FOUND`.
pub(crate) fn missing_path_win32_error(path: &Path) -> u32 {
    match path.parent() {
        Some(parent) => match fs::symlink_metadata(parent) {
            Ok(meta) if meta.is_dir() => ERROR_FILE_NOT_FOUND,
            _ => ERROR_PATH_NOT_FOUND,
        },
        None => ERROR_FILE_NOT_FOUND,
    }
}

/// Translate a guest Win32 path (e.g. `D:\data\hello.bin`, `G:/data/hello.bin`,
/// `\\?\D:\data\hello.bin`, or `data\hello.bin`) into a normalized [`nyxia_vfs::TitleVfs`] path.
///
/// Rejects `..` traversal, NUL bytes, empty paths, and UNC network paths.
pub fn translate_guest_path(raw: &str) -> HleResult<String> {
    if raw.contains('\0') {
        return Err(HleError::InvalidArgument(
            "guest path contains NUL byte".into(),
        ));
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HleError::InvalidArgument("guest path is empty".into()));
    }

    let without_device_prefix = strip_device_prefix(trimmed)
        .map_err(|_| HleError::InvalidArgument(format!("unsupported UNC path: {raw}")))?;

    let rel = if let Some(after_drive) = strip_drive_prefix(without_device_prefix) {
        after_drive
    } else {
        without_device_prefix
    };

    let norm = normalize_path(rel)?;
    if norm.is_empty() {
        return Err(HleError::InvalidArgument(format!(
            "guest path refers to VFS root rather than a file: {raw}"
        )));
    }
    Ok(norm)
}

fn strip_drive_prefix(path: &str) -> Option<&str> {
    let bytes = path.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        let rest = &path[2..];
        Some(rest.trim_start_matches(['\\', '/']))
    } else {
        None
    }
}

#[derive(Debug)]
enum FileOpErr {
    AccessDenied,
    InvalidParam(String),
}

impl FileOpErr {
    fn apply_last_error(&self) {
        let code = match self {
            Self::AccessDenied => ERROR_ACCESS_DENIED,
            Self::InvalidParam(_) => ERROR_INVALID_PARAMETER,
        };
        set_last_error(code);
    }

    fn into_hle_error(self) -> HleError {
        match self {
            Self::AccessDenied => HleError::InvalidArgument("access denied".into()),
            Self::InvalidParam(msg) => HleError::InvalidArgument(msg),
        }
    }
}

impl KernelContext {
    /// Ensure the host directory for `drive` exists and resolve normalized relative path `rel`
    /// strictly inside that drive root, rejecting symlinks, reparse points, and any escape.
    ///
    /// Returns `(canonical_drive_root, resolved_host_path)`.
    pub(crate) fn resolve_sandboxed_path(
        &self,
        drive: ConsoleDrive,
        rel: &str,
    ) -> Result<(PathBuf, PathBuf), u32> {
        let storage_root = self.storage.root().ok_or(ERROR_ACCESS_DENIED)?;
        let drive_dir = storage_root.join(drive.dir_name());
        fs::create_dir_all(&drive_dir).map_err(|_| ERROR_ACCESS_DENIED)?;
        if drive == ConsoleDrive::Temp {
            let _ = fs::create_dir_all(drive_dir.join("Temp"));
        }

        if let Ok(meta) = fs::symlink_metadata(&drive_dir)
            && is_symlink_or_reparse(&meta)
        {
            return Err(ERROR_ACCESS_DENIED);
        }
        let canon_storage = fs::canonicalize(storage_root).map_err(|_| ERROR_ACCESS_DENIED)?;
        let canon_root = fs::canonicalize(&drive_dir).map_err(|_| ERROR_ACCESS_DENIED)?;
        if !canon_root.starts_with(&canon_storage) {
            return Err(ERROR_ACCESS_DENIED);
        }

        if rel.is_empty() {
            return Ok((canon_root.clone(), canon_root));
        }

        let mut current = canon_root.clone();
        let mut deepest_existing = canon_root.clone();
        let mut saw_missing = false;

        for seg in rel.split('/') {
            if seg.is_empty()
                || seg == "."
                || seg == ".."
                || seg.contains('\0')
                || seg.contains(':')
            {
                return Err(ERROR_INVALID_PARAMETER);
            }
            current.push(seg);
            if !saw_missing {
                match fs::symlink_metadata(&current) {
                    Ok(meta) => {
                        if is_symlink_or_reparse(&meta) {
                            return Err(ERROR_ACCESS_DENIED);
                        }
                        deepest_existing = current.clone();
                    }
                    Err(e) if e.kind() == ErrorKind::NotFound => {
                        saw_missing = true;
                    }
                    Err(e) => {
                        return Err(io_err_to_win32(&e, Some(&current)));
                    }
                }
            }
        }

        let canon_existing =
            fs::canonicalize(&deepest_existing).map_err(|_| ERROR_ACCESS_DENIED)?;
        if !canon_existing.starts_with(&canon_root) {
            return Err(ERROR_ACCESS_DENIED);
        }

        Ok((canon_root, current))
    }

    fn create_host_file(
        &self,
        drive: ConsoleDrive,
        rel: &str,
        desired_access: u32,
        creation_disposition: u32,
    ) -> u64 {
        if !matches!(
            creation_disposition,
            CREATE_NEW | CREATE_ALWAYS | OPEN_EXISTING | OPEN_ALWAYS | TRUNCATE_EXISTING
        ) {
            set_last_error(ERROR_INVALID_PARAMETER);
            return INVALID_HANDLE_VALUE;
        }

        if rel.is_empty() {
            set_last_error(ERROR_ACCESS_DENIED);
            return INVALID_HANDLE_VALUE;
        }

        let (_, host_path) = match self.resolve_sandboxed_path(drive, rel) {
            Ok(pair) => pair,
            Err(code) => {
                set_last_error(code);
                return INVALID_HANDLE_VALUE;
            }
        };

        let Some(parent) = host_path.parent() else {
            set_last_error(ERROR_PATH_NOT_FOUND);
            return INVALID_HANDLE_VALUE;
        };
        match fs::symlink_metadata(parent) {
            Ok(meta) if is_symlink_or_reparse(&meta) => {
                set_last_error(ERROR_ACCESS_DENIED);
                return INVALID_HANDLE_VALUE;
            }
            Ok(meta) if meta.is_dir() => {}
            _ => {
                set_last_error(ERROR_PATH_NOT_FOUND);
                return INVALID_HANDLE_VALUE;
            }
        }

        let readable = (desired_access & (GENERIC_READ | GENERIC_ALL | FILE_READ_DATA)) != 0;
        let writable = (desired_access & (GENERIC_WRITE | GENERIC_ALL | FILE_WRITE_DATA)) != 0;
        let append_only = !writable && (desired_access & FILE_APPEND_DATA) != 0;
        let os_write = writable || append_only;
        let os_read = readable || !os_write;

        let existing_meta = fs::symlink_metadata(&host_path).ok();
        if let Some(ref meta) = existing_meta {
            if is_symlink_or_reparse(meta) || meta.is_dir() {
                set_last_error(ERROR_ACCESS_DENIED);
                return INVALID_HANDLE_VALUE;
            }
        }

        let (file, last_err) = match creation_disposition {
            CREATE_NEW => match OpenOptions::new()
                .read(os_read)
                .write(true)
                .create_new(true)
                .open(&host_path)
            {
                Ok(f) => (f, ERROR_SUCCESS),
                Err(e) if e.kind() == ErrorKind::AlreadyExists => {
                    set_last_error(ERROR_FILE_EXISTS);
                    return INVALID_HANDLE_VALUE;
                }
                Err(e) => {
                    set_last_error(io_err_to_win32(&e, Some(&host_path)));
                    return INVALID_HANDLE_VALUE;
                }
            },
            CREATE_ALWAYS => match OpenOptions::new()
                .read(os_read)
                .write(true)
                .create_new(true)
                .open(&host_path)
            {
                Ok(f) => (f, ERROR_SUCCESS),
                Err(e) if e.kind() == ErrorKind::AlreadyExists => {
                    if !writable {
                        set_last_error(ERROR_ACCESS_DENIED);
                        return INVALID_HANDLE_VALUE;
                    }
                    match OpenOptions::new()
                        .read(os_read)
                        .write(true)
                        .truncate(true)
                        .open(&host_path)
                    {
                        Ok(f) => (f, ERROR_ALREADY_EXISTS),
                        Err(e2) => {
                            set_last_error(io_err_to_win32(&e2, Some(&host_path)));
                            return INVALID_HANDLE_VALUE;
                        }
                    }
                }
                Err(e) => {
                    set_last_error(io_err_to_win32(&e, Some(&host_path)));
                    return INVALID_HANDLE_VALUE;
                }
            },
            OPEN_EXISTING => match OpenOptions::new()
                .read(os_read)
                .write(os_write)
                .open(&host_path)
            {
                Ok(f) => (f, ERROR_SUCCESS),
                Err(e) => {
                    set_last_error(io_err_to_win32(&e, Some(&host_path)));
                    return INVALID_HANDLE_VALUE;
                }
            },
            OPEN_ALWAYS => match OpenOptions::new()
                .read(os_read)
                .write(true)
                .create_new(true)
                .open(&host_path)
            {
                Ok(f) => (f, ERROR_SUCCESS),
                Err(e) if e.kind() == ErrorKind::AlreadyExists => match OpenOptions::new()
                    .read(os_read)
                    .write(os_write)
                    .open(&host_path)
                {
                    Ok(f) => (f, ERROR_ALREADY_EXISTS),
                    Err(e2) => {
                        set_last_error(io_err_to_win32(&e2, Some(&host_path)));
                        return INVALID_HANDLE_VALUE;
                    }
                },
                Err(e) => {
                    set_last_error(io_err_to_win32(&e, Some(&host_path)));
                    return INVALID_HANDLE_VALUE;
                }
            },
            TRUNCATE_EXISTING => {
                if !writable {
                    set_last_error(ERROR_ACCESS_DENIED);
                    return INVALID_HANDLE_VALUE;
                }
                match OpenOptions::new()
                    .read(os_read)
                    .write(true)
                    .truncate(true)
                    .open(&host_path)
                {
                    Ok(f) => (f, ERROR_SUCCESS),
                    Err(e) => {
                        set_last_error(io_err_to_win32(&e, Some(&host_path)));
                        return INVALID_HANDLE_VALUE;
                    }
                }
            }
            _ => unreachable!(),
        };

        if file.metadata().map(|m| m.is_dir()).unwrap_or(false) {
            set_last_error(ERROR_ACCESS_DENIED);
            return INVALID_HANDLE_VALUE;
        }

        let display_path = format!("{}:/{rel}", drive.dir_name());
        let handle = self.handles.insert_file(Arc::new(FileHandleState::new_host(
            file,
            display_path,
            readable,
            writable,
            append_only,
        )));
        set_last_error(last_err);
        handle.raw()
    }

    /// Open a file from a writable console virtual drive (`settings:`, `t:`, `p:`, `pls:`)
    /// or read-only [`nyxia_vfs::TitleVfs`].
    ///
    /// Returns [`INVALID_HANDLE_VALUE`] on failure and updates `GetLastError`.
    pub fn create_file(
        &self,
        guest_path: &str,
        desired_access: u32,
        creation_disposition: u32,
    ) -> u64 {
        match parse_guest_path_route(guest_path) {
            Ok(GuestPathRoute::Writable { drive, rel }) => {
                return self.create_host_file(drive, &rel, desired_access, creation_disposition);
            }
            Err(code) => {
                set_last_error(code);
                return INVALID_HANDLE_VALUE;
            }
            Ok(GuestPathRoute::TitleVfs) => {}
        }

        // TitleVfs remains strictly read-only.
        if (desired_access & (GENERIC_WRITE | GENERIC_ALL | FILE_WRITE_DATA | FILE_APPEND_DATA))
            != 0
            || matches!(
                creation_disposition,
                CREATE_NEW | CREATE_ALWAYS | TRUNCATE_EXISTING
            )
        {
            set_last_error(ERROR_ACCESS_DENIED);
            return INVALID_HANDLE_VALUE;
        }
        if creation_disposition != 0
            && creation_disposition != OPEN_EXISTING
            && creation_disposition != OPEN_ALWAYS
        {
            set_last_error(ERROR_INVALID_PARAMETER);
            return INVALID_HANDLE_VALUE;
        }

        let norm = match translate_guest_path(guest_path) {
            Ok(p) => p,
            Err(_) => {
                set_last_error(ERROR_INVALID_PARAMETER);
                return INVALID_HANDLE_VALUE;
            }
        };

        match self.vfs.open(&norm) {
            Ok(vfs_handle) => {
                let handle = self
                    .handles
                    .insert_file(Arc::new(FileHandleState::new(vfs_handle, norm)));
                let err = if creation_disposition == OPEN_ALWAYS {
                    ERROR_ALREADY_EXISTS
                } else {
                    ERROR_SUCCESS
                };
                set_last_error(err);
                handle.raw()
            }
            Err(VfsError::NotFound(_)) => {
                set_last_error(ERROR_FILE_NOT_FOUND);
                INVALID_HANDLE_VALUE
            }
            Err(_) => {
                set_last_error(ERROR_ACCESS_DENIED);
                INVALID_HANDLE_VALUE
            }
        }
    }

    /// Read up to `buf.len()` bytes sequentially from file `handle`, advancing its cursor.
    pub fn read_file(&self, handle: u64, buf: &mut [u8]) -> HleResult<u32> {
        // The host kernel may write the buffer itself, which fails on a write-tracked page.
        let _writing = nyxia_os::write_track::host_write(buf.as_mut_ptr() as usize, buf.len());
        let h = HleHandle::from_raw(handle);
        let state = match self.handles.get_file(h) {
            Ok(s) => s,
            Err(err) => {
                set_last_error(ERROR_INVALID_HANDLE);
                return Err(err);
            }
        };
        let mut op_err: Option<FileOpErr> = None;
        let res = state.with_cursor_mut(|cur| match state.backing() {
            FileBacking::Vfs {
                handle: vfs_handle,
                size,
            } => {
                if buf.is_empty() || *cur >= *size {
                    return Ok(0u32);
                }
                let n = self.vfs.read_at(vfs_handle, *cur, buf)?;
                let bytes_read = u32::try_from(n).map_err(|_| {
                    let e = FileOpErr::InvalidParam("read size exceeds u32".into());
                    let hle = e.into_hle_error();
                    op_err = Some(FileOpErr::InvalidParam("read size exceeds u32".into()));
                    hle
                })?;
                *cur = cur.saturating_add(n as u64);
                Ok(bytes_read)
            }
            FileBacking::Host { readable, .. } => {
                if !*readable {
                    op_err = Some(FileOpErr::AccessDenied);
                    return Err(HleError::InvalidArgument("access denied".into()));
                }
                if buf.is_empty() {
                    return Ok(0u32);
                }
                let n = state.host_read_at(*cur, buf).map_err(|e| {
                    op_err = Some(FileOpErr::InvalidParam(e.to_string()));
                    HleError::InvalidArgument(e.to_string())
                })?;
                let bytes_read = u32::try_from(n).map_err(|_| {
                    op_err = Some(FileOpErr::InvalidParam("read size exceeds u32".into()));
                    HleError::InvalidArgument("read size exceeds u32".into())
                })?;
                *cur = cur.saturating_add(n as u64);
                Ok(bytes_read)
            }
        });
        match &res {
            Ok(_) => set_last_error(ERROR_SUCCESS),
            Err(_) => {
                if let Some(e) = op_err {
                    e.apply_last_error();
                } else {
                    set_last_error(ERROR_INVALID_PARAMETER);
                }
            }
        }
        res
    }

    /// Read up to `buf.len()` bytes from file `handle` at explicit byte `offset`
    /// without mutating the sequential read cursor.
    ///
    /// Returns `(bytes_read, is_eof)` where `is_eof` is `true` when `offset >= size`
    /// and `!buf.is_empty()`.
    pub fn read_file_at(&self, handle: u64, offset: u64, buf: &mut [u8]) -> HleResult<(u32, bool)> {
        let _writing = nyxia_os::write_track::host_write(buf.as_mut_ptr() as usize, buf.len());
        let h = HleHandle::from_raw(handle);
        let state = match self.handles.get_file(h) {
            Ok(s) => s,
            Err(err) => {
                set_last_error(ERROR_INVALID_HANDLE);
                return Err(err);
            }
        };
        let mut op_err: Option<FileOpErr> = None;
        let res = match state.backing() {
            FileBacking::Vfs {
                handle: vfs_handle,
                size,
            } => {
                if buf.is_empty() {
                    Ok((0u32, false))
                } else if offset >= *size {
                    Ok((0u32, true))
                } else {
                    self.vfs
                        .read_at(vfs_handle, offset, buf)
                        .map_err(HleError::from)
                        .and_then(|n| {
                            u32::try_from(n).map(|b| (b, false)).map_err(|_| {
                                op_err =
                                    Some(FileOpErr::InvalidParam("read size exceeds u32".into()));
                                HleError::InvalidArgument("read size exceeds u32".into())
                            })
                        })
                }
            }
            FileBacking::Host { readable, .. } => {
                if !*readable {
                    op_err = Some(FileOpErr::AccessDenied);
                    Err(HleError::InvalidArgument("access denied".into()))
                } else if buf.is_empty() {
                    Ok((0u32, false))
                } else {
                    match state.query_size() {
                        Err(e) => {
                            let msg = e.to_string();
                            op_err = Some(FileOpErr::InvalidParam(msg.clone()));
                            Err(HleError::InvalidArgument(msg))
                        }
                        Ok(size) if offset >= size => Ok((0u32, true)),
                        Ok(_) => state
                            .host_read_at(offset, buf)
                            .map_err(|e| {
                                let msg = e.to_string();
                                op_err = Some(FileOpErr::InvalidParam(msg.clone()));
                                HleError::InvalidArgument(msg)
                            })
                            .and_then(|n| {
                                u32::try_from(n).map(|b| (b, false)).map_err(|_| {
                                    op_err = Some(FileOpErr::InvalidParam(
                                        "read size exceeds u32".into(),
                                    ));
                                    HleError::InvalidArgument("read size exceeds u32".into())
                                })
                            }),
                    }
                }
            }
        };
        match &res {
            Ok((_, true)) => set_last_error(ERROR_HANDLE_EOF),
            Ok((_, false)) => set_last_error(ERROR_SUCCESS),
            Err(_) => {
                if let Some(e) = op_err {
                    e.apply_last_error();
                } else {
                    set_last_error(ERROR_INVALID_PARAMETER);
                }
            }
        }
        res
    }

    /// Write `buf` sequentially to a writable host-backed file `handle`, advancing its cursor.
    ///
    /// Rejects read-only `TitleVfs` handles and handles opened without write access with
    /// `ERROR_ACCESS_DENIED`.
    pub fn write_file(&self, handle: u64, buf: &[u8]) -> HleResult<u32> {
        let h = HleHandle::from_raw(handle);
        let state = match self.handles.get_file(h) {
            Ok(s) => s,
            Err(err) => {
                set_last_error(ERROR_INVALID_HANDLE);
                return Err(err);
            }
        };
        let mut op_err: Option<FileOpErr> = None;
        let res = state.with_cursor_mut(|cur| match state.backing() {
            FileBacking::Vfs { .. } => {
                op_err = Some(FileOpErr::AccessDenied);
                Err(HleError::InvalidArgument("access denied".into()))
            }
            FileBacking::Host {
                writable,
                append_only,
                ..
            } => {
                if !*writable && !*append_only {
                    op_err = Some(FileOpErr::AccessDenied);
                    return Err(HleError::InvalidArgument("access denied".into()));
                }
                if buf.is_empty() {
                    return Ok(0u32);
                }
                let n = if *append_only {
                    let (start, written) = state.host_append(buf).map_err(|e| {
                        op_err = Some(FileOpErr::InvalidParam(e.to_string()));
                        HleError::InvalidArgument(e.to_string())
                    })?;
                    *cur = start.saturating_add(written as u64);
                    written
                } else {
                    let written = state.host_write_at(*cur, buf).map_err(|e| {
                        op_err = Some(FileOpErr::InvalidParam(e.to_string()));
                        HleError::InvalidArgument(e.to_string())
                    })?;
                    *cur = cur.saturating_add(written as u64);
                    written
                };
                u32::try_from(n).map_err(|_| {
                    op_err = Some(FileOpErr::InvalidParam("write size exceeds u32".into()));
                    HleError::InvalidArgument("write size exceeds u32".into())
                })
            }
        });
        match &res {
            Ok(_) => set_last_error(ERROR_SUCCESS),
            Err(_) => {
                if let Some(e) = op_err {
                    e.apply_last_error();
                } else {
                    set_last_error(ERROR_INVALID_PARAMETER);
                }
            }
        }
        res
    }

    /// Write `buf` to a writable host-backed file `handle` at explicit byte `offset`
    /// without mutating the sequential cursor.
    ///
    /// Rejects read-only `TitleVfs` handles and handles opened without write access with
    /// `ERROR_ACCESS_DENIED`.
    pub fn write_file_at(&self, handle: u64, offset: u64, buf: &[u8]) -> HleResult<u32> {
        let h = HleHandle::from_raw(handle);
        let state = match self.handles.get_file(h) {
            Ok(s) => s,
            Err(err) => {
                set_last_error(ERROR_INVALID_HANDLE);
                return Err(err);
            }
        };
        match state.backing() {
            FileBacking::Vfs { .. } => {
                set_last_error(ERROR_ACCESS_DENIED);
                Err(HleError::InvalidArgument("access denied".into()))
            }
            FileBacking::Host {
                writable,
                append_only,
                ..
            } => {
                if !*writable && !*append_only {
                    set_last_error(ERROR_ACCESS_DENIED);
                    return Err(HleError::InvalidArgument("access denied".into()));
                }
                if buf.is_empty() {
                    set_last_error(ERROR_SUCCESS);
                    return Ok(0);
                }
                let n = if *append_only {
                    state
                        .host_append(buf)
                        .map(|(_, written)| written)
                        .map_err(|e| {
                            set_last_error(io_err_to_win32(&e, None));
                            HleError::InvalidArgument(e.to_string())
                        })?
                } else {
                    state.host_write_at(offset, buf).map_err(|e| {
                        set_last_error(io_err_to_win32(&e, None));
                        HleError::InvalidArgument(e.to_string())
                    })?
                };
                let bytes_written = u32::try_from(n).map_err(|_| {
                    set_last_error(ERROR_INVALID_PARAMETER);
                    HleError::InvalidArgument("write size exceeds u32".into())
                })?;
                set_last_error(ERROR_SUCCESS);
                Ok(bytes_written)
            }
        }
    }

    /// Truncate or extend a writable host-backed file handle to the current sequential cursor.
    pub fn set_end_of_file(&self, handle: u64) -> HleResult<()> {
        let h = HleHandle::from_raw(handle);
        let state = match self.handles.get_file(h) {
            Ok(s) => s,
            Err(err) => {
                set_last_error(ERROR_INVALID_HANDLE);
                return Err(err);
            }
        };
        let mut op_err: Option<FileOpErr> = None;
        let res = state.with_cursor_mut(|cur| match state.backing() {
            FileBacking::Vfs { .. } => {
                op_err = Some(FileOpErr::AccessDenied);
                Err(HleError::InvalidArgument("access denied".into()))
            }
            FileBacking::Host { writable, .. } => {
                if !*writable {
                    op_err = Some(FileOpErr::AccessDenied);
                    return Err(HleError::InvalidArgument("access denied".into()));
                }
                state.host_set_len(*cur).map_err(|e| {
                    op_err = Some(FileOpErr::InvalidParam(e.to_string()));
                    HleError::InvalidArgument(e.to_string())
                })
            }
        });
        match &res {
            Ok(()) => set_last_error(ERROR_SUCCESS),
            Err(_) => {
                if let Some(e) = op_err {
                    e.apply_last_error();
                } else {
                    set_last_error(ERROR_INVALID_PARAMETER);
                }
            }
        }
        res
    }

    /// Flush buffered writes of a writable host-backed file handle to durable storage.
    pub fn flush_file_buffers(&self, handle: u64) -> HleResult<()> {
        let h = HleHandle::from_raw(handle);
        let state = match self.handles.get_file(h) {
            Ok(s) => s,
            Err(err) => {
                set_last_error(ERROR_INVALID_HANDLE);
                return Err(err);
            }
        };
        match state.backing() {
            FileBacking::Vfs { .. } => {
                set_last_error(ERROR_ACCESS_DENIED);
                Err(HleError::InvalidArgument("access denied".into()))
            }
            FileBacking::Host {
                writable,
                append_only,
                ..
            } => {
                if !*writable && !*append_only {
                    set_last_error(ERROR_ACCESS_DENIED);
                    return Err(HleError::InvalidArgument("access denied".into()));
                }
                state.host_sync_all().map_err(|e| {
                    set_last_error(io_err_to_win32(&e, None));
                    HleError::InvalidArgument(e.to_string())
                })?;
                set_last_error(ERROR_SUCCESS);
                Ok(())
            }
        }
    }

    /// Reposition the sequential cursor of file `handle`.
    pub fn set_file_pointer_ex(
        &self,
        handle: u64,
        distance: i64,
        move_method: u32,
    ) -> HleResult<u64> {
        let h = HleHandle::from_raw(handle);
        let state = match self.handles.get_file(h) {
            Ok(s) => s,
            Err(err) => {
                set_last_error(ERROR_INVALID_HANDLE);
                return Err(err);
            }
        };
        let res = state.with_cursor_mut(|cur| {
            let anchor = match move_method {
                FILE_BEGIN => 0i128,
                FILE_CURRENT => i128::from(*cur),
                FILE_END => {
                    let size = state
                        .query_size()
                        .map_err(|e| HleError::InvalidArgument(e.to_string()))?;
                    i128::from(size)
                }
                _ => {
                    return Err(HleError::InvalidArgument(format!(
                        "unsupported move_method {move_method}"
                    )));
                }
            };
            let target = anchor + i128::from(distance);
            if target < 0 {
                return Err(HleError::InvalidArgument("negative file seek".into()));
            }
            let next = u64::try_from(target)
                .map_err(|_| HleError::InvalidArgument("file seek offset overflow".into()))?;
            *cur = next;
            Ok(next)
        });
        match &res {
            Ok(_) => set_last_error(ERROR_SUCCESS),
            Err(HleError::InvalidHandle(_)) => set_last_error(ERROR_INVALID_HANDLE),
            Err(HleError::InvalidArgument(msg)) if msg.contains("negative") => {
                set_last_error(ERROR_NEGATIVE_SEEK);
            }
            Err(_) => set_last_error(ERROR_INVALID_PARAMETER),
        }
        res
    }

    /// Query the byte length of opened file `handle`.
    pub fn get_file_size_ex(&self, handle: u64) -> HleResult<u64> {
        let h = HleHandle::from_raw(handle);
        let state = match self.handles.get_file(h) {
            Ok(s) => s,
            Err(err) => {
                set_last_error(ERROR_INVALID_HANDLE);
                return Err(err);
            }
        };
        let res = state
            .query_size()
            .map_err(|e| HleError::InvalidArgument(e.to_string()));
        match &res {
            Ok(_) => set_last_error(ERROR_SUCCESS),
            Err(_) => set_last_error(ERROR_INVALID_PARAMETER),
        }
        res
    }

    /// Close an open file or event handle.
    pub fn close_handle(&self, handle: u64) -> HleResult<()> {
        let res = self.handles.close(HleHandle::from_raw(handle));
        match &res {
            Ok(()) => set_last_error(ERROR_SUCCESS),
            Err(_) => set_last_error(ERROR_INVALID_HANDLE),
        }
        res
    }
}
