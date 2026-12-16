//! Core `TitleVfs` trait and metadata types.

use crate::error::VfsResult;
use crate::szvd::SzvdReader;

/// Kind of node inside a [`TitleVfs`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VfsNodeKind {
    /// Regular byte-addressable file.
    File,
    /// Directory containing child entries.
    Directory,
}

/// Metadata for a file or directory in a [`TitleVfs`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VfsMetadata {
    /// Uncompressed byte length (`0` for directories).
    pub size: u64,
    /// File or directory kind.
    pub kind: VfsNodeKind,
    /// Platform-neutral attribute flags (`1 = read-only`).
    pub attributes: u32,
}

/// One directory child returned by [`TitleVfs::read_dir`].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct VfsDirEntry {
    /// Entry base name (single path segment, no slashes).
    pub name: String,
    /// Normalized relative path from the VFS root.
    pub path: String,
    /// Node kind.
    pub kind: VfsNodeKind,
    /// Uncompressed size (`0` for directories).
    pub size: u64,
    /// Attribute flags.
    pub attributes: u32,
}

/// Opaque handle to an opened file within a [`TitleVfs`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VfsFileHandle {
    pub(crate) vfs_id: u64,
    pub(crate) entry_id: u64,
    pub(crate) size: u64,
}

impl VfsFileHandle {
    /// Uncompressed byte length of the opened file.
    #[must_use]
    pub const fn size(&self) -> u64 {
        self.size
    }
}

/// Summary produced by [`TitleVfs::verify`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifyReport {
    /// Number of files verified.
    pub files_verified: u64,
    /// Number of unique chunks verified.
    pub chunks_verified: u64,
    /// Total uncompressed bytes covered across verified chunks.
    pub bytes_verified: u64,
    /// Root BLAKE3 digest of the verified container (zero if composite/none).
    pub root_hash: [u8; 32],
    /// Whether a Merkle internal-node tree was present and verified.
    pub merkle_verified: bool,
}

/// Unified thread-safe title virtual filesystem interface.
///
/// Implementations must be `Send + Sync` and support concurrent lock-free
/// random-access reads via [`TitleVfs::read_at`].
pub trait TitleVfs: Send + Sync {
    /// Open a file by normalized UTF-8 forward-slash path.
    ///
    /// Lookup checks an exact-case match first and falls back to
    /// case-insensitive matching.
    fn open(&self, path: &str) -> VfsResult<VfsFileHandle>;

    /// Read up to `buf.len()` bytes starting at `offset` using positional I/O.
    ///
    /// Returns the number of bytes read (`0` when `offset >= file_size` or
    /// `buf.is_empty()`). Takes `&self` and must be safe for concurrent calls
    /// across threads without mutating a shared cursor.
    fn read_at(&self, handle: &VfsFileHandle, offset: u64, buf: &mut [u8]) -> VfsResult<usize>;

    /// Query metadata for a file or directory.
    fn stat(&self, path: &str) -> VfsResult<VfsMetadata>;

    /// List direct children of directory `path`.
    fn read_dir(&self, path: &str) -> VfsResult<Vec<VfsDirEntry>>;

    /// Verify container integrity (streaming BLAKE3 / Merkle check).
    fn verify(&self) -> VfsResult<VerifyReport>;

    /// Downcast hook for [`LayeredVfs`](crate::LayeredVfs) to inspect `.szvd`
    /// whiteouts and resolve `ParentRef` chunks.
    #[doc(hidden)]
    fn as_szvd(&self) -> Option<&SzvdReader> {
        None
    }
}

/// Allocate a globally unique VFS instance identifier for handle validation.
pub(crate) fn next_vfs_id() -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT_VFS_ID: AtomicU64 = AtomicU64::new(1);
    NEXT_VFS_ID.fetch_add(1, Ordering::Relaxed)
}

/// Positional OS read that loops over partial reads and `Interrupted` errors
/// without touching any shared file cursor.
pub(crate) fn pread_some(
    file: &std::fs::File,
    mut offset: u64,
    mut buf: &mut [u8],
) -> std::io::Result<usize> {
    let mut total = 0usize;
    while !buf.is_empty() {
        let n = pread_once(file, offset, buf)?;
        if n == 0 {
            break;
        }
        total += n;
        offset = offset.saturating_add(n as u64);
        buf = &mut buf[n..];
    }
    Ok(total)
}

/// Positional OS read that requires `buf.len()` bytes unless EOF occurs early.
pub(crate) fn pread_exact(
    file: &std::fs::File,
    offset: u64,
    buf: &mut [u8],
) -> std::io::Result<()> {
    let n = pread_some(file, offset, buf)?;
    if n < buf.len() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::UnexpectedEof,
            format!(
                "unexpected EOF at offset {offset}: wanted {} bytes, got {n}",
                buf.len()
            ),
        ));
    }
    Ok(())
}

fn pread_once(file: &std::fs::File, offset: u64, buf: &mut [u8]) -> std::io::Result<usize> {
    loop {
        let res = {
            #[cfg(windows)]
            {
                use std::os::windows::fs::FileExt;
                file.seek_read(buf, offset)
            }
            #[cfg(unix)]
            {
                use std::os::unix::fs::FileExt;
                file.read_at(buf, offset)
            }
        };
        match res {
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            other => return other,
        }
    }
}
