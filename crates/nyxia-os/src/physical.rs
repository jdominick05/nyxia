//! Cross-platform anonymous shared memory backing for physical-page aliasing.
//!
//! Public signatures expose zero Win32 or POSIX types. Each [`PhysicalSection`]
//! owns an anonymous OS backing store (pagefile-backed section on Windows,
//! `memfd_create` on Linux, `shm_open` + immediate `shm_unlink` on macOS) and a
//! persistent host-accessible linear read/write view for direct scatter/gather I/O.

use crate::error::{OsError, OsResult};
use crate::memory::ALLOCATION_GRANULARITY;

#[cfg(target_os = "linux")]
use crate::linux::LinuxPhysicalSection as PlatformPhysicalSection;
#[cfg(target_os = "macos")]
use crate::macos::DarwinPhysicalSection as PlatformPhysicalSection;
#[cfg(windows)]
use crate::windows::WindowsPhysicalSection as PlatformPhysicalSection;

/// Anonymous shared memory section backing a batch of physical pages.
#[derive(Debug)]
pub struct PhysicalSection {
    inner: PlatformPhysicalSection,
    size: usize,
}

impl PhysicalSection {
    /// Allocate a zero-initialized anonymous shared memory section of `size` bytes.
    ///
    /// `size` must be non-zero and a multiple of [`ALLOCATION_GRANULARITY`] (64 KiB).
    pub fn allocate(size: usize) -> OsResult<Self> {
        if size == 0 {
            return Err(OsError::InvalidArgument(
                "physical section size must be non-zero",
            ));
        }
        if !size.is_multiple_of(ALLOCATION_GRANULARITY) {
            return Err(OsError::InvalidArgument(
                "physical section size must be a multiple of 64 KiB",
            ));
        }
        let inner = PlatformPhysicalSection::allocate(size)?;
        Ok(Self { inner, size })
    }

    /// Total size of this physical backing section in bytes.
    #[must_use]
    pub const fn size(&self) -> usize {
        self.size
    }

    /// Copy `src` into `[offset, offset + src.len())` of the section's linear host view.
    ///
    /// Writes are immediately visible through every virtual address mapping aliased
    /// to the same section range.
    pub fn write_at(&self, offset: usize, src: &[u8]) -> OsResult<()> {
        let end = offset
            .checked_add(src.len())
            .ok_or(OsError::InvalidArgument("write offset + len overflow"))?;
        if end > self.size {
            return Err(OsError::InvalidAddress);
        }
        if src.is_empty() {
            return Ok(());
        }
        // SAFETY: `[offset, end)` is strictly within the live mapped linear view of
        // `self.size` bytes. Using raw pointer copy avoids creating overlapping Rust
        // `&mut [u8]` references when guest VAs alias the same backing memory.
        unsafe {
            std::ptr::copy_nonoverlapping(
                src.as_ptr(),
                self.inner.view_ptr().add(offset),
                src.len(),
            );
        }
        Ok(())
    }

    /// Copy `[offset, offset + dst.len())` from the section's linear host view into `dst`.
    pub fn read_at(&self, offset: usize, dst: &mut [u8]) -> OsResult<()> {
        let end = offset
            .checked_add(dst.len())
            .ok_or(OsError::InvalidArgument("read offset + len overflow"))?;
        if end > self.size {
            return Err(OsError::InvalidAddress);
        }
        if dst.is_empty() {
            return Ok(());
        }
        // SAFETY: `[offset, end)` is strictly within the live mapped linear view of
        // `self.size` bytes. Using raw pointer copy avoids creating overlapping Rust
        // `&[u8]` references when guest VAs alias the same backing memory.
        unsafe {
            std::ptr::copy_nonoverlapping(
                self.inner.view_ptr().add(offset) as *const u8,
                dst.as_mut_ptr(),
                dst.len(),
            );
        }
        Ok(())
    }

    pub(crate) fn inner(&self) -> &PlatformPhysicalSection {
        &self.inner
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use crate::default_memory;
    use crate::error::OsError;
    use crate::memory::{ALLOCATION_GRANULARITY, PhysicalMapping};

    use super::PhysicalSection;

    #[test]
    fn physical_section_read_write_roundtrip_and_bounds() {
        assert!(matches!(
            PhysicalSection::allocate(0),
            Err(OsError::InvalidArgument(_))
        ));
        assert!(matches!(
            PhysicalSection::allocate(4096),
            Err(OsError::InvalidArgument(_))
        ));

        let sec = PhysicalSection::allocate(2 * ALLOCATION_GRANULARITY).unwrap();
        assert_eq!(sec.size(), 2 * ALLOCATION_GRANULARITY);

        let payload: Vec<u8> = (0..512u32)
            .map(|i| (i.wrapping_mul(29) ^ 0x5A) as u8)
            .collect();
        let off = ALLOCATION_GRANULARITY - 128;
        sec.write_at(off, &payload).unwrap();

        let mut out = vec![0u8; payload.len()];
        sec.read_at(off, &mut out).unwrap();
        assert_eq!(out, payload);

        // Empty read/write at boundary succeeds; past-end fails.
        sec.write_at(sec.size(), &[]).unwrap();
        sec.read_at(sec.size(), &mut []).unwrap();
        assert!(matches!(
            sec.write_at(sec.size() - 4, &[1, 2, 3, 4, 5]),
            Err(OsError::InvalidAddress)
        ));
        assert!(matches!(
            sec.read_at(sec.size() - 2, &mut out[..4]),
            Err(OsError::InvalidAddress)
        ));
    }

    #[test]
    fn physical_aliasing_and_remap_persistence() {
        let mem = default_memory();
        let sec = Arc::new(PhysicalSection::allocate(2 * ALLOCATION_GRANULARITY).unwrap());
        let va1 = mem
            .reserve_physical_at(None, 2 * ALLOCATION_GRANULARITY, ALLOCATION_GRANULARITY)
            .unwrap();
        let va2 = mem
            .reserve_physical_at(None, 2 * ALLOCATION_GRANULARITY, ALLOCATION_GRANULARITY)
            .unwrap();
        let va3 = mem
            .reserve_physical_at(None, ALLOCATION_GRANULARITY, ALLOCATION_GRANULARITY)
            .unwrap();

        let map_page0 = PhysicalMapping {
            va_offset: 0,
            len: ALLOCATION_GRANULARITY,
            section: Arc::clone(&sec),
            section_offset: ALLOCATION_GRANULARITY as u64,
        };
        mem.map_physical_runs(
            &va1,
            0,
            ALLOCATION_GRANULARITY,
            std::slice::from_ref(&map_page0),
        )
        .unwrap();
        mem.map_physical_runs(
            &va2,
            0,
            ALLOCATION_GRANULARITY,
            std::slice::from_ref(&map_page0),
        )
        .unwrap();

        let pattern = [0xDEu8, 0xAD, 0xBE, 0xEF, 0x12, 0x34, 0x56, 0x78];
        // SAFETY: page 0 of both `va1` and `va2` is mapped RW to `sec[64K..128K)`.
        unsafe {
            std::ptr::copy_nonoverlapping(pattern.as_ptr(), va1.as_mut_ptr(), pattern.len());
            let mut seen = [0u8; 8];
            std::ptr::copy_nonoverlapping(va2.as_ptr(), seen.as_mut_ptr(), seen.len());
            assert_eq!(seen, pattern);
        }

        // Direct host linear read observes the VA1 write.
        let mut host_seen = [0u8; 8];
        sec.read_at(ALLOCATION_GRANULARITY, &mut host_seen).unwrap();
        assert_eq!(host_seen, pattern);

        // Unmap VA1; VA2 still observes the bytes.
        mem.unmap_physical(&va1, 0, ALLOCATION_GRANULARITY).unwrap();
        unsafe {
            let mut seen = [0u8; 8];
            std::ptr::copy_nonoverlapping(va2.as_ptr(), seen.as_mut_ptr(), seen.len());
            assert_eq!(seen, pattern);
        }

        // Unmap VA2, remap into VA3, verify data persisted.
        mem.unmap_physical(&va2, 0, ALLOCATION_GRANULARITY).unwrap();
        mem.map_physical_runs(&va3, 0, ALLOCATION_GRANULARITY, &[map_page0])
            .unwrap();
        unsafe {
            let mut seen = [0u8; 8];
            std::ptr::copy_nonoverlapping(va3.as_ptr(), seen.as_mut_ptr(), seen.len());
            assert_eq!(seen, pattern);
        }

        mem.free(va3).unwrap();
        mem.free(va2).unwrap();
        mem.free(va1).unwrap();
    }

    #[test]
    fn physical_coalesced_map_partial_middle_unmap_and_remap() {
        let mem = default_memory();
        let pages = 4usize;
        let total = pages * ALLOCATION_GRANULARITY;
        let sec = Arc::new(PhysicalSection::allocate(total).unwrap());
        let region = mem
            .reserve_physical_at(None, total, ALLOCATION_GRANULARITY)
            .unwrap();

        let full_run = PhysicalMapping {
            va_offset: 0,
            len: total,
            section: Arc::clone(&sec),
            section_offset: 0,
        };
        mem.map_physical_runs(&region, 0, total, &[full_run])
            .unwrap();

        for p in 0..pages {
            // SAFETY: all 4 pages are mapped RW.
            unsafe {
                *region.as_mut_ptr().add(p * ALLOCATION_GRANULARITY) = 0xA0 + p as u8;
            }
        }

        // Unmap the middle 2 pages (pages 1 and 2), leaving pages 0 and 3 mapped.
        mem.unmap_physical(&region, ALLOCATION_GRANULARITY, 2 * ALLOCATION_GRANULARITY)
            .unwrap();
        unsafe {
            assert_eq!(*region.as_ptr(), 0xA0);
            assert_eq!(*region.as_ptr().add(3 * ALLOCATION_GRANULARITY), 0xA3);
        }

        // Remap page 1 to page 3's backing and page 2 to page 0's backing.
        let runs = [
            PhysicalMapping {
                va_offset: ALLOCATION_GRANULARITY,
                len: ALLOCATION_GRANULARITY,
                section: Arc::clone(&sec),
                section_offset: (3 * ALLOCATION_GRANULARITY) as u64,
            },
            PhysicalMapping {
                va_offset: 2 * ALLOCATION_GRANULARITY,
                len: ALLOCATION_GRANULARITY,
                section: Arc::clone(&sec),
                section_offset: 0,
            },
        ];
        mem.map_physical_runs(
            &region,
            ALLOCATION_GRANULARITY,
            2 * ALLOCATION_GRANULARITY,
            &runs,
        )
        .unwrap();
        unsafe {
            assert_eq!(*region.as_ptr(), 0xA0);
            assert_eq!(*region.as_ptr().add(ALLOCATION_GRANULARITY), 0xA3);
            assert_eq!(*region.as_ptr().add(2 * ALLOCATION_GRANULARITY), 0xA0);
            assert_eq!(*region.as_ptr().add(3 * ALLOCATION_GRANULARITY), 0xA3);
        }

        // Release while still mapped must unmap, coalesce, and free cleanly.
        mem.free(region).unwrap();
    }

    #[test]
    fn physical_validation_rejects_unaligned_and_overlapping_runs() {
        let mem = default_memory();
        let sec = Arc::new(PhysicalSection::allocate(2 * ALLOCATION_GRANULARITY).unwrap());
        let region = mem
            .reserve_physical_at(None, 2 * ALLOCATION_GRANULARITY, ALLOCATION_GRANULARITY)
            .unwrap();

        assert!(matches!(
            mem.map_physical_runs(&region, 4096, ALLOCATION_GRANULARITY, &[],),
            Err(OsError::InvalidArgument(_))
        ));
        let overlapping = [
            PhysicalMapping {
                va_offset: 0,
                len: ALLOCATION_GRANULARITY,
                section: Arc::clone(&sec),
                section_offset: 0,
            },
            PhysicalMapping {
                va_offset: 0,
                len: ALLOCATION_GRANULARITY,
                section: Arc::clone(&sec),
                section_offset: ALLOCATION_GRANULARITY as u64,
            },
        ];
        assert!(matches!(
            mem.map_physical_runs(&region, 0, 2 * ALLOCATION_GRANULARITY, &overlapping),
            Err(OsError::InvalidArgument(_))
        ));

        mem.free(region).unwrap();
    }

    #[test]
    fn physical_unmap_flanked_by_free_placeholders_coalesces_cleanly() {
        let mem = default_memory();
        let total = 3 * ALLOCATION_GRANULARITY;
        let sec = Arc::new(PhysicalSection::allocate(total).unwrap());
        let region = mem
            .reserve_physical_at(None, total, ALLOCATION_GRANULARITY)
            .unwrap();

        // Map only the middle page (page 1), leaving free placeholders on both sides (pages 0 and 2).
        let mid_run = PhysicalMapping {
            va_offset: ALLOCATION_GRANULARITY,
            len: ALLOCATION_GRANULARITY,
            section: Arc::clone(&sec),
            section_offset: 0,
        };
        mem.map_physical_runs(
            &region,
            ALLOCATION_GRANULARITY,
            ALLOCATION_GRANULARITY,
            &[mid_run],
        )
        .unwrap();
        // SAFETY: page 1 is mapped RW.
        unsafe {
            *region.as_mut_ptr().add(ALLOCATION_GRANULARITY) = 0x5E;
        }

        // Unmapping page 1 merges left + middle + right pairwise back into one free placeholder.
        mem.unmap_physical(&region, ALLOCATION_GRANULARITY, ALLOCATION_GRANULARITY)
            .unwrap();

        // Mapping all 3 pages as a single run succeeds only if coalescing restored the full span.
        let full_run = PhysicalMapping {
            va_offset: 0,
            len: total,
            section: Arc::clone(&sec),
            section_offset: 0,
        };
        mem.map_physical_runs(&region, 0, total, &[full_run])
            .unwrap();
        // SAFETY: page 0 now aliases `sec[0..64K)`, which still holds `0x5E`.
        unsafe {
            assert_eq!(*region.as_ptr(), 0x5E);
        }

        mem.free(region).unwrap();
    }

    #[test]
    fn physical_private_commit_decommit_then_map() {
        use crate::memory::MemoryProtection;

        let mem = default_memory();
        let size = ALLOCATION_GRANULARITY;
        let sec = Arc::new(PhysicalSection::allocate(size).unwrap());
        let region = mem
            .reserve_physical_at(None, size, ALLOCATION_GRANULARITY)
            .unwrap();

        // Commit privately, write, decommit back to free placeholder, then map physical section.
        mem.commit(&region, 0, size, MemoryProtection::ReadWrite)
            .unwrap();
        // SAFETY: `region` is privately committed RW.
        unsafe {
            *region.as_mut_ptr() = 0x11;
        }
        mem.decommit(&region, 0, size).unwrap();

        sec.write_at(0, &[0x7A]).unwrap();
        let run = PhysicalMapping {
            va_offset: 0,
            len: size,
            section: Arc::clone(&sec),
            section_offset: 0,
        };
        mem.map_physical_runs(&region, 0, size, std::slice::from_ref(&run))
            .unwrap();
        // SAFETY: `region` now aliases `sec[0..size)`.
        unsafe {
            assert_eq!(*region.as_ptr(), 0x7A);
        }
        mem.free(region).unwrap();

        // Direct private commit -> map_physical_runs (without intervening decommit).
        let region2 = mem
            .reserve_physical_at(None, 3 * size, ALLOCATION_GRANULARITY)
            .unwrap();
        mem.commit(&region2, 0, size, MemoryProtection::ReadWrite)
            .unwrap();
        // Adjacent larger private block [size, 3*size).
        mem.commit(&region2, size, 2 * size, MemoryProtection::ReadWrite)
            .unwrap();
        // Aligned decommit covering the smaller block fully and larger block partially.
        mem.decommit(&region2, 0, 2 * size).unwrap();
        // Direct physical map over the released smaller block succeeds without extra decommit.
        mem.commit(&region2, 0, size, MemoryProtection::ReadWrite)
            .unwrap();
        mem.map_physical_runs(&region2, 0, size, &[run]).unwrap();
        unsafe {
            assert_eq!(*region2.as_ptr(), 0x7A);
        }
        mem.free(region2).unwrap();
    }
}
