//! Typed errors for `nyxia-vfs`.

use thiserror::Error;

/// Result type returned by `TitleVfs` and `.szvd` operations.
pub type VfsResult<T> = Result<T, VfsError>;

/// Errors produced by title virtual filesystem operations.
#[derive(Debug, Error)]
pub enum VfsError {
    /// Target file or directory does not exist (or is hidden by a whiteout).
    #[error("path not found: {0}")]
    NotFound(String),

    /// Path is malformed (empty component, `..` traversal, NUL byte, or invalid UTF-8).
    #[error("invalid VFS path: {0}")]
    InvalidPath(String),

    /// Path refers to a directory where a file was expected, or vice versa.
    #[error("node kind mismatch at {path}: expected {expected}")]
    KindMismatch {
        /// Normalized path.
        path: String,
        /// Expected node kind.
        expected: &'static str,
    },

    /// File handle does not belong to this VFS instance or has been closed.
    #[error("invalid or stale VFS file handle")]
    InvalidHandle,

    /// `.szvd` container header, footer, or metadata is malformed or unsupported.
    #[error("invalid .szvd format: {0}")]
    InvalidFormat(String),

    /// CRC-32C, BLAKE3 chunk hash, or Merkle root verification failed.
    #[error("integrity mismatch: {0}")]
    IntegrityMismatch(String),

    /// Operation or feature is unsupported by this VFS implementation.
    #[error("unsupported VFS operation: {0}")]
    Unsupported(&'static str),

    /// Operation was cancelled by the caller via [`CancelToken`](crate::CancelToken).
    #[error("operation cancelled")]
    Cancelled,

    /// Underlying OS I/O failure.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}
