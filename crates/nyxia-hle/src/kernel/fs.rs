//! Guest virtual filesystem path translation and file I/O methods on [`KernelContext`].

use std::sync::Arc;

use nyxia_vfs::{VfsError, normalize_path};

use crate::error::{HleError, HleResult};
use crate::handles::{FileHandleState, HleHandle, INVALID_HANDLE_VALUE};

use super::{
    CREATE_ALWAYS, CREATE_NEW, ERROR_ACCESS_DENIED, ERROR_ALREADY_EXISTS, ERROR_FILE_NOT_FOUND,
    ERROR_HANDLE_EOF, ERROR_INVALID_HANDLE, ERROR_INVALID_PARAMETER, ERROR_NEGATIVE_SEEK,
    ERROR_SUCCESS, FILE_BEGIN, FILE_CURRENT, FILE_END, GENERIC_WRITE, KernelContext, OPEN_ALWAYS,
    OPEN_EXISTING, TRUNCATE_EXISTING, set_last_error,
};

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

    let without_device_prefix = if let Some(rest) = trimmed.strip_prefix(r"\\?\") {
        rest
    } else if let Some(rest) = trimmed.strip_prefix(r"\\.\") {
        rest
    } else if trimmed.starts_with(r"\\") || trimmed.starts_with("//") {
        return Err(HleError::InvalidArgument(format!(
            "unsupported UNC path: {raw}"
        )));
    } else {
        trimmed
    };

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

impl KernelContext {
    /// Open a read-only file from [`nyxia_vfs::TitleVfs`] using guest path translation.
    ///
    /// Returns [`INVALID_HANDLE_VALUE`] on failure and updates `GetLastError`.
    pub fn create_file(
        &self,
        guest_path: &str,
        desired_access: u32,
        creation_disposition: u32,
    ) -> u64 {
        if (desired_access & GENERIC_WRITE) != 0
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
        let h = HleHandle::from_raw(handle);
        let read = self.handles.get_file(h).and_then(|state| {
            state.with_cursor_mut(|cur| {
                if buf.is_empty() || *cur >= state.size {
                    return Ok(0u32);
                }
                let n = self.vfs.read_at(&state.vfs_handle, *cur, buf)?;
                let bytes_read = u32::try_from(n)
                    .map_err(|_| HleError::InvalidArgument("read size exceeds u32".into()))?;
                *cur = cur.saturating_add(n as u64);
                Ok(bytes_read)
            })
        });
        match &read {
            Ok(_) => set_last_error(ERROR_SUCCESS),
            Err(HleError::InvalidHandle(_)) => set_last_error(ERROR_INVALID_HANDLE),
            Err(_) => set_last_error(ERROR_INVALID_PARAMETER),
        }
        read
    }

    /// Read up to `buf.len()` bytes from file `handle` at explicit byte `offset`
    /// without mutating the sequential read cursor.
    ///
    /// Returns `(bytes_read, is_eof)` where `is_eof` is `true` when `offset >= size`
    /// and `!buf.is_empty()`.
    pub fn read_file_at(&self, handle: u64, offset: u64, buf: &mut [u8]) -> HleResult<(u32, bool)> {
        let h = HleHandle::from_raw(handle);
        let read = self.handles.get_file(h).and_then(|state| {
            if buf.is_empty() {
                return Ok((0u32, false));
            }
            if offset >= state.size {
                return Ok((0u32, true));
            }
            let n = self.vfs.read_at(&state.vfs_handle, offset, buf)?;
            let bytes_read = u32::try_from(n)
                .map_err(|_| HleError::InvalidArgument("read size exceeds u32".into()))?;
            Ok((bytes_read, false))
        });
        match &read {
            Ok((_, true)) => set_last_error(ERROR_HANDLE_EOF),
            Ok((_, false)) => set_last_error(ERROR_SUCCESS),
            Err(HleError::InvalidHandle(_)) => set_last_error(ERROR_INVALID_HANDLE),
            Err(_) => set_last_error(ERROR_INVALID_PARAMETER),
        }
        read
    }

    /// Reposition the sequential read cursor of file `handle`.
    pub fn set_file_pointer_ex(
        &self,
        handle: u64,
        distance: i64,
        move_method: u32,
    ) -> HleResult<u64> {
        let h = HleHandle::from_raw(handle);
        let res = self.handles.get_file(h).and_then(|state| {
            state.with_cursor_mut(|cur| {
                let anchor = match move_method {
                    FILE_BEGIN => 0i128,
                    FILE_CURRENT => i128::from(*cur),
                    FILE_END => i128::from(state.size),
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
            })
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
        let res = self.handles.get_file(h).map(|state| state.size);
        match &res {
            Ok(_) => set_last_error(ERROR_SUCCESS),
            Err(HleError::InvalidHandle(_)) => set_last_error(ERROR_INVALID_HANDLE),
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
