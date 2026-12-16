//! Structured error types for `nyxia-hle`.

use thiserror::Error;

/// Result type returned by `nyxia-hle` operations.
pub type HleResult<T> = Result<T, HleError>;

/// Errors produced by PE32+ parsing, image loading, export resolution, and HLE calls.
#[derive(Debug, Error)]
pub enum HleError {
    /// Input bytes do not form a valid PE32+ (AMD64) image.
    #[error("invalid PE32+ image: {0}")]
    InvalidPe(String),

    /// COFF machine field is not AMD64 (`0x8664`).
    #[error("unsupported COFF machine architecture: {0:#06x} (expected AMD64 0x8664)")]
    UnsupportedMachine(u16),

    /// An RVA, file offset, table length, or section extent violated image bounds.
    #[error("PE bounds violation: {0}")]
    BoundsViolation(String),

    /// An imported DLL symbol could not be resolved against the export registry.
    #[error("unresolved import: {module}!{symbol}")]
    UnresolvedImport {
        /// Imported module name.
        module: String,
        /// Imported symbol name or `#ordinal`.
        symbol: String,
    },

    /// Virtual memory operation failed in `nyxia-os`.
    #[error("host memory error: {0}")]
    Memory(#[from] nyxia_os::OsError),

    /// Title virtual filesystem operation failed in `nyxia-vfs`.
    #[error("VFS error: {0}")]
    Vfs(#[from] nyxia_vfs::VfsError),

    /// Handle value is invalid, closed, or of the wrong object kind.
    #[error("invalid HLE handle: {0:#x}")]
    InvalidHandle(u64),

    /// Invalid guest or caller argument.
    #[error("invalid HLE argument: {0}")]
    InvalidArgument(String),

    /// Base relocation failed due to missing/corrupt `.reloc` data or out-of-bounds offset.
    #[error("base relocation out of bounds or unsupported: {0}")]
    RelocationOutOfBounds(String),
}
