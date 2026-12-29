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
#[cfg(test)]
#[allow(dead_code)]
#[path = "../../nyxia-os/src/test_wait.rs"]
mod test_wait;

pub use adapter::{RawImageAdapter, XvdAdapter};
pub use chunk_cache::{
    ChunkCacheStats, DEFAULT_CHUNK_CACHE_BYTES, MAX_ENV_CHUNK_CACHE_MB, default_chunk_cache_bytes,
    default_fast_read, parse_chunk_cache_bytes_env, parse_fast_read_env,
};
pub use error::{VfsError, VfsResult};
pub use layered::LayeredVfs;
pub use loose::LooseDirVfs;
pub use path::normalize_path;
pub use progress::{CancelToken, ProgressPhase, ProgressSnapshot};
pub use szvd::{
    ChunkEntry, ChunkKind, MAX_THREADS, SzvdInfo, SzvdOptions, SzvdReader, SzvdWriter, szvd_extract,
};
pub use vfs::{TitleVfs, VerifyReport, VfsDirEntry, VfsFileHandle, VfsMetadata, VfsNodeKind};
