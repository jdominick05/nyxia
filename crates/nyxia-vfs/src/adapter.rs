//! Clean-room adapter interfaces for future raw disk / XVD image mounting.

use crate::error::VfsResult;
use crate::vfs::TitleVfs;

/// Low-level random-access block device / raw image reader interface.
///
/// Slice 1 defines the neutral trait surface; concrete filesystem parsers
/// (such as clean-room XVD / GPT / UDF adapters) implement [`XvdAdapter`] in
/// subsequent slices without changing [`TitleVfs`] consumers.
pub trait RawImageAdapter: Send + Sync {
    /// Logical sector size in bytes (typically `512` or `4096`).
    fn sector_size(&self) -> u32;

    /// Total addressable byte size of the backing image.
    fn total_bytes(&self) -> u64;

    /// Read bytes starting at byte `offset` into `buf`.
    fn read_image_at(&self, offset: u64, buf: &mut [u8]) -> VfsResult<usize>;
}

/// Mountable raw XVD/disk image adapter exposing files through [`TitleVfs`].
pub trait XvdAdapter: TitleVfs {
    /// Access the underlying block/raw image reader.
    fn raw_image(&self) -> &dyn RawImageAdapter;
}
