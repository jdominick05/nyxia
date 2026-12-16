//! Clean-room title virtual filesystem (`TitleVfs`) and `.szvd` v1 seekable
//! Zstd virtual disk implementation.

pub mod adapter;
pub mod error;
pub mod layered;
pub mod loose;
pub mod path;
pub mod szvd;
pub mod vfs;

mod crc32c;

pub use adapter::{RawImageAdapter, XvdAdapter};
pub use error::{VfsError, VfsResult};
pub use layered::LayeredVfs;
pub use loose::LooseDirVfs;
pub use path::normalize_path;
pub use szvd::{
    ChunkEntry, ChunkKind, SzvdInfo, SzvdOptions, SzvdReader, SzvdWriter, szvd_extract,
};
pub use vfs::{TitleVfs, VerifyReport, VfsDirEntry, VfsFileHandle, VfsMetadata, VfsNodeKind};
