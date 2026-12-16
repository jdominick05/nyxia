//! Neutral error types for `nyxia-os`.

use thiserror::Error;

/// Result type returned by `nyxia-os` operations.
pub type OsResult<T> = Result<T, OsError>;

/// Platform-neutral OS abstraction error.
#[derive(Debug, Error)]
pub enum OsError {
    /// Caller supplied an invalid size, alignment, offset, or flag combination.
    #[error("invalid OS argument: {0}")]
    InvalidArgument(&'static str),

    /// Host virtual or physical memory allocation failed.
    #[error("out of memory")]
    OutOfMemory,

    /// Address range or protection operation was rejected by the OS.
    #[error("invalid virtual address or range")]
    InvalidAddress,

    /// Capability is not implemented on this host platform or configuration.
    #[error("unsupported OS capability: {0}")]
    Unsupported(&'static str),

    /// Underlying OS error.
    #[error("OS I/O error: {0}")]
    Io(#[from] std::io::Error),
}
