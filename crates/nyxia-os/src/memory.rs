//! Neutral virtual memory reservation, commit, protection, and release traits.

use crate::error::{OsError, OsResult};

/// Virtual reservation alignment granularity (64 KiB).
pub const ALLOCATION_GRANULARITY: usize = 64 * 1024;

/// Page protection modes exposed by [`HostMemory`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MemoryProtection {
    /// No read, write, or execute access.
    NoAccess,
    /// Read-only access.
    ReadOnly,
    /// Read/write access.
    ReadWrite,
    /// Execute-only access.
    Execute,
    /// Execute and read access.
    ExecuteRead,
    /// Execute, read, and write access.
    ExecuteReadWrite,
}

/// Owned virtual address reservation returned by [`HostMemory::reserve`].
///
/// Must be released via [`HostMemory::free`] rather than dropped silently.
#[derive(Debug, PartialEq, Eq)]
pub struct VirtualRegion {
    base: usize,
    size: usize,
    write_watch: bool,
}

impl VirtualRegion {
    /// Construct a region descriptor from platform-neutral fields.
    #[must_use]
    pub const fn from_raw(base: usize, size: usize, write_watch: bool) -> Self {
        Self {
            base,
            size,
            write_watch,
        }
    }

    /// Base virtual address of the reservation.
    #[must_use]
    pub const fn base(&self) -> usize {
        self.base
    }

    /// Total reserved size in bytes.
    #[must_use]
    pub const fn size(&self) -> usize {
        self.size
    }

    /// Whether the reservation was created with dirty-page write-watch tracking.
    #[must_use]
    pub const fn is_write_watched(&self) -> bool {
        self.write_watch
    }

    /// Raw read-only base pointer into the virtual reservation.
    #[must_use]
    pub const fn as_ptr(&self) -> *const u8 {
        self.base as *const u8
    }

    /// Raw mutable base pointer into the virtual reservation.
    #[must_use]
    pub const fn as_mut_ptr(&self) -> *mut u8 {
        self.base as *mut u8
    }
}

/// Validate `(offset, size)` subrange inside `region` against page granularity.
pub(crate) fn validate_subrange(
    region: &VirtualRegion,
    offset: usize,
    size: usize,
    page_size: usize,
) -> OsResult<usize> {
    if size == 0 {
        return Err(OsError::InvalidArgument("subrange size must be non-zero"));
    }
    if !offset.is_multiple_of(page_size) || !size.is_multiple_of(page_size) {
        return Err(OsError::InvalidArgument(
            "offset and size must be page-aligned",
        ));
    }
    let end = offset
        .checked_add(size)
        .ok_or(OsError::InvalidArgument("offset + size overflow"))?;
    if end > region.size() {
        return Err(OsError::InvalidAddress);
    }
    region
        .base()
        .checked_add(offset)
        .ok_or(OsError::InvalidAddress)
}

/// Validate reservation size and alignment (`>= 64 KiB`, power of two).
pub(crate) fn validate_reserve_args(size: usize, alignment: usize) -> OsResult<usize> {
    if size == 0 {
        return Err(OsError::InvalidArgument("reserve size must be non-zero"));
    }
    let eff_align = if alignment == 0 {
        ALLOCATION_GRANULARITY
    } else {
        alignment
    };
    if !eff_align.is_power_of_two() || eff_align < ALLOCATION_GRANULARITY {
        return Err(OsError::InvalidArgument(
            "alignment must be a power of two >= 64 KiB",
        ));
    }
    if !size.is_multiple_of(ALLOCATION_GRANULARITY) {
        return Err(OsError::InvalidArgument(
            "reserve size must be a multiple of 64 KiB",
        ));
    }
    Ok(eff_align)
}

/// Cross-platform virtual memory reservation and page-protection trait.
pub trait HostMemory: Send + Sync {
    /// OS virtual page size in bytes (typically `4096`).
    fn page_size(&self) -> usize;

    /// OS virtual reservation granularity in bytes (`65536`).
    fn allocation_granularity(&self) -> usize {
        ALLOCATION_GRANULARITY
    }

    /// Reserve an unbacked virtual address range of `size` bytes aligned to `alignment`.
    ///
    /// `alignment` of `0` defaults to [`ALLOCATION_GRANULARITY`] (64 KiB).
    fn reserve(&self, size: usize, alignment: usize) -> OsResult<VirtualRegion>;

    /// Reserve an unbacked virtual address range of `size` bytes, optionally
    /// attempting to map at `preferred_base` first.
    ///
    /// When `preferred_base` is unavailable or unaligned, implementations fall
    /// back gracefully to any available virtual address aligned to `alignment`.
    fn reserve_at(
        &self,
        preferred_base: Option<usize>,
        size: usize,
        alignment: usize,
    ) -> OsResult<VirtualRegion>;

    /// Reserve a virtual address range with hardware/OS dirty-page write-watch
    /// tracking enabled when supported by the platform.
    fn reserve_watched(&self, size: usize, alignment: usize) -> OsResult<VirtualRegion>;

    /// Commit backing memory for `[offset, offset + size)` with `prot`.
    fn commit(
        &self,
        region: &VirtualRegion,
        offset: usize,
        size: usize,
        prot: MemoryProtection,
    ) -> OsResult<()>;

    /// Decommit backing memory for `[offset, offset + size)`.
    fn decommit(&self, region: &VirtualRegion, offset: usize, size: usize) -> OsResult<()>;

    /// Update page protection for committed range `[offset, offset + size)`.
    fn protect(
        &self,
        region: &VirtualRegion,
        offset: usize,
        size: usize,
        prot: MemoryProtection,
    ) -> OsResult<()>;

    /// Release the entire virtual reservation.
    fn free(&self, region: VirtualRegion) -> OsResult<()>;
}
