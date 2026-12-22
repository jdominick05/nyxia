//! Neutral virtual memory reservation, commit, protection, and release traits.

use crate::error::{OsError, OsResult};
use crate::physical::PhysicalSection;
use std::sync::Arc;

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

/// Validate `offset`, `len`, and `runs` for [`HostMemory::map_physical_runs`].
///
/// Returns `region.base() + offset` on success.
pub(crate) fn validate_physical_runs(
    region: &VirtualRegion,
    offset: usize,
    len: usize,
    runs: &[PhysicalMapping],
) -> OsResult<usize> {
    let range_base = validate_subrange(region, offset, len, ALLOCATION_GRANULARITY)?;
    let range_end_off = offset
        .checked_add(len)
        .ok_or(OsError::InvalidArgument("mapping range overflow"))?;
    let mut prev_end_off = offset;
    for run in runs {
        if run.len == 0
            || !run.va_offset.is_multiple_of(ALLOCATION_GRANULARITY)
            || !run.len.is_multiple_of(ALLOCATION_GRANULARITY)
            || !run
                .section_offset
                .is_multiple_of(ALLOCATION_GRANULARITY as u64)
        {
            return Err(OsError::InvalidArgument(
                "physical mapping run must be non-empty and 64 KiB-aligned",
            ));
        }
        if run.va_offset < prev_end_off {
            return Err(OsError::InvalidArgument(
                "physical mapping runs must be sorted and non-overlapping",
            ));
        }
        let run_end_off = run
            .va_offset
            .checked_add(run.len)
            .ok_or(OsError::InvalidArgument("physical mapping run overflow"))?;
        if run_end_off > range_end_off {
            return Err(OsError::InvalidAddress);
        }
        let sec_end = run
            .section_offset
            .checked_add(run.len as u64)
            .ok_or(OsError::InvalidArgument("section offset overflow"))?;
        if sec_end > run.section.size() as u64 {
            return Err(OsError::InvalidAddress);
        }
        prev_end_off = run_end_off;
    }
    Ok(range_base)
}

/// Compute uncovered `(gap_offset, gap_len)` subranges within `[offset, offset + len)`
/// given non-overlapping `runs` (handled regardless of input run order).
#[cfg(any(unix, test))]
pub(crate) fn uncovered_physical_gaps(
    offset: usize,
    len: usize,
    runs: &[PhysicalMapping],
) -> OsResult<Vec<(usize, usize)>> {
    let range_end = offset
        .checked_add(len)
        .ok_or(OsError::InvalidArgument("mapping range overflow"))?;
    let mut covered: Vec<(usize, usize)> = runs
        .iter()
        .map(|r| (r.va_offset, r.va_offset.saturating_add(r.len)))
        .collect();
    covered.sort_unstable_by_key(|&(start, _)| start);

    let mut gaps = Vec::new();
    let mut cursor = offset;
    for (start, end) in covered {
        let clamped_start = start.min(range_end);
        if clamped_start > cursor {
            gaps.push((cursor, clamped_start - cursor));
        }
        cursor = cursor.max(end.min(range_end));
    }
    if cursor < range_end {
        gaps.push((cursor, range_end - cursor));
    }
    Ok(gaps)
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

/// Descriptor for a contiguous physical-section view mapped into a physical-mappable
/// virtual address reservation via [`HostMemory::map_physical_runs`].
#[derive(Debug, Clone)]
pub struct PhysicalMapping {
    /// Byte offset from the base of the target [`VirtualRegion`].
    pub va_offset: usize,
    /// Mapping length in bytes (non-zero, multiple of [`ALLOCATION_GRANULARITY`]).
    pub len: usize,
    /// Backing anonymous shared memory section.
    pub section: Arc<PhysicalSection>,
    /// Byte offset within `section` (multiple of [`ALLOCATION_GRANULARITY`]).
    pub section_offset: u64,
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

    /// Reserve a virtual address range suitable for physical-page aliasing via
    /// [`HostMemory::map_physical_runs`].
    ///
    /// On Windows, this reserves a `MEM_RESERVE_PLACEHOLDER` region via `VirtualAlloc2`.
    /// On Unix, any `PROT_NONE` anonymous reservation supports `MAP_SHARED | MAP_FIXED`.
    fn reserve_physical_at(
        &self,
        preferred_base: Option<usize>,
        size: usize,
        alignment: usize,
    ) -> OsResult<VirtualRegion> {
        self.reserve_at(preferred_base, size, alignment)
    }

    /// Replace `[offset, offset + len)` inside a physical-mappable `region` by
    /// unmapping any existing views in that range and mapping `runs`.
    ///
    /// Any subrange of `[offset, offset + len)` not covered by `runs` remains unmapped.
    fn map_physical_runs(
        &self,
        _region: &VirtualRegion,
        _offset: usize,
        _len: usize,
        _runs: &[PhysicalMapping],
    ) -> OsResult<()> {
        Err(OsError::Unsupported(
            "physical page aliasing is not supported by this HostMemory backend",
        ))
    }

    /// Unmap any physical views overlapping `[offset, offset + len)` inside a
    /// physical-mappable `region`, preserving the underlying reservation.
    fn unmap_physical(&self, region: &VirtualRegion, offset: usize, len: usize) -> OsResult<()> {
        self.decommit(region, offset, len)
    }

    /// Release the entire virtual reservation.
    fn free(&self, region: VirtualRegion) -> OsResult<()>;
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use crate::physical::PhysicalSection;

    use super::{ALLOCATION_GRANULARITY, PhysicalMapping, uncovered_physical_gaps};

    #[test]
    fn uncovered_physical_gaps_handles_empty_full_and_scattered_runs() {
        let g = ALLOCATION_GRANULARITY;
        let sec = Arc::new(PhysicalSection::allocate(4 * g).unwrap());

        // Empty runs: entire range is one uncovered gap.
        assert_eq!(
            uncovered_physical_gaps(g, 4 * g, &[]).unwrap(),
            vec![(g, 4 * g)]
        );

        // Contiguous runs covering the full target range produce zero gaps.
        let full = [
            PhysicalMapping {
                va_offset: g,
                len: 2 * g,
                section: Arc::clone(&sec),
                section_offset: 0,
            },
            PhysicalMapping {
                va_offset: 3 * g,
                len: 2 * g,
                section: Arc::clone(&sec),
                section_offset: (2 * g) as u64,
            },
        ];
        assert!(uncovered_physical_gaps(g, 4 * g, &full).unwrap().is_empty());

        // Unsorted runs with leading, middle, and trailing gaps.
        let scattered = [
            PhysicalMapping {
                va_offset: 3 * g,
                len: g,
                section: Arc::clone(&sec),
                section_offset: g as u64,
            },
            PhysicalMapping {
                va_offset: g,
                len: g,
                section: Arc::clone(&sec),
                section_offset: 0,
            },
        ];
        assert_eq!(
            uncovered_physical_gaps(0, 5 * g, &scattered).unwrap(),
            vec![(0, g), (2 * g, g), (4 * g, g)]
        );
    }
}
