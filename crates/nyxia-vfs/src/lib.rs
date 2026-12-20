//! Clean-room title virtual filesystem (`TitleVfs`) and `.szvd` v1 seekable
//! Zstd virtual disk implementation.

pub mod adapter;
pub mod error;
pub mod layered;
pub mod loose;
pub mod path;
pub mod progress;
pub mod szvd;
pub mod vfs;

mod chunk_cache;
mod crc32c;
mod szvd_pipeline;

pub use adapter::{RawImageAdapter, XvdAdapter};
pub use chunk_cache::{ChunkCacheStats, DEFAULT_CHUNK_CACHE_BYTES};
pub use error::{VfsError, VfsResult};
pub use layered::LayeredVfs;
pub use loose::LooseDirVfs;
pub use path::normalize_path;
pub use progress::{CancelToken, ProgressPhase, ProgressSnapshot};
pub use szvd::{
    ChunkEntry, ChunkKind, MAX_THREADS, SzvdInfo, SzvdOptions, SzvdReader, SzvdWriter, szvd_extract,
};
pub use vfs::{TitleVfs, VerifyReport, VfsDirEntry, VfsFileHandle, VfsMetadata, VfsNodeKind};
