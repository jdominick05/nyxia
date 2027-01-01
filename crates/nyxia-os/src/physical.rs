//! Cross-platform anonymous shared memory backing for physical-page aliasing.
//!
//! Public signatures expose zero Win32 or POSIX types. Each [`PhysicalSection`]
//! owns an anonymous OS backing store (pagefile-backed section on Windows,
//! `memfd_create` on Linux, `shm_open` + immediate `shm_unlink` on macOS) and a
//! persistent host-accessible linear read/write view for direct scatter/gather I/O.

use crate::error::{OsError, OsResult};
use crate::ledger::{self, SectionCharge, SectionLedger};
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
    #[cfg_attr(not(windows), allow(dead_code))]
    ledger: &'static SectionLedger,
    _charge: SectionCharge,
}

impl PhysicalSection {
    /// Allocate a zero-initialized anonymous shared memory section of `size` bytes.
    ///
    /// `size` must be non-zero and a multiple of [`ALLOCATION_GRANULARITY`] (64 KiB).
    pub fn allocate(size: usize) -> OsResult<Self> {
        Self::allocate_in(size, &ledger::PROCESS)
    }

    pub(crate) fn allocate_in(size: usize, ledger: &'static SectionLedger) -> OsResult<Self> {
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
        Ok(Self {
            inner,
            size,
            ledger,
            _charge: ledger.charge_committed(size),
        })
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
        // No guest page was written through, so no fault can have noted this.
        crate::write_track::section_written(
            self.inner.view_ptr() as usize,
            offset as u64,
            src.len(),
        );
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

    /// Charge a guest-visible view of `len` bytes to this section's ledger.
    #[cfg(windows)]
    pub(crate) fn charge_view(&self, len: usize) -> SectionCharge {
        self.ledger.charge_mapped(len)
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

    #[test]
    fn physical_concurrent_reader_survives_partial_unmap_and_remap() {
        use std::sync::Barrier;
        use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
        use std::thread;

        let mem = default_memory();
        let g = ALLOCATION_GRANULARITY;
        let pages = 8usize;
        let total = pages * g;
        let sec = Arc::new(PhysicalSection::allocate(total).unwrap());
        let region = mem.reserve_physical_at(None, total, g).unwrap();

        let full_run = PhysicalMapping {
            va_offset: 0,
            len: total,
            section: Arc::clone(&sec),
            section_offset: 0,
        };
        mem.map_physical_runs(&region, 0, total, &[full_run])
            .unwrap();

        const SENTINEL_0: u64 = 0xCAFE_BABE_1111_0000;
        const SENTINEL_4: u64 = 0xCAFE_BABE_2222_0004;
        const SENTINEL_7: u64 = 0xCAFE_BABE_3333_0007;
        let addr0 = region.base();
        let addr4 = region.base() + 4 * g;
        let addr7 = region.base() + 7 * g;

        // SAFETY: pages 0, 4, and 7 are mapped RW on 64 KiB-aligned addresses (`u64`-aligned).
        unsafe {
            std::ptr::write_volatile(addr0 as *mut u64, SENTINEL_0);
            std::ptr::write_volatile(addr4 as *mut u64, SENTINEL_4);
            std::ptr::write_volatile(addr7 as *mut u64, SENTINEL_7);
        }

        let started = Arc::new(Barrier::new(3));
        let stop = Arc::new(AtomicBool::new(false));
        let total_reads = Arc::new(AtomicU64::new(0));

        let mut readers = Vec::new();
        for _ in 0..2 {
            let started = Arc::clone(&started);
            let stop = Arc::clone(&stop);
            let total_reads = Arc::clone(&total_reads);
            readers.push(thread::spawn(move || {
                started.wait();
                let mut local_reads = 0u64;
                while !stop.load(Ordering::Relaxed) || local_reads == 0 {
                    // SAFETY: pages 0, 4, and 7 are never unmapped or modified while readers run.
                    let (v0, v4, v7) = unsafe {
                        (
                            std::ptr::read_volatile(addr0 as *const u64),
                            std::ptr::read_volatile(addr4 as *const u64),
                            std::ptr::read_volatile(addr7 as *const u64),
                        )
                    };
                    assert_eq!(v0, SENTINEL_0);
                    assert_eq!(v4, SENTINEL_4);
                    assert_eq!(v7, SENTINEL_7);
                    local_reads += 1;
                    if (local_reads & 0x3FF) == 0 {
                        total_reads.fetch_add(1024, Ordering::Relaxed);
                    }
                }
                total_reads.fetch_add(local_reads & 0x3FF, Ordering::Relaxed);
            }));
        }

        started.wait();
        for iter in 0..250usize {
            // Unmap interior ranges directly adjacent to untouched sibling pages 0, 4, and 7.
            mem.unmap_physical(&region, g, 3 * g).unwrap();
            mem.unmap_physical(&region, 5 * g, 2 * g).unwrap();

            // Remap interior ranges using alternating backing offsets and coalesced vs split runs.
            if iter % 2 == 0 {
                let run_a = PhysicalMapping {
                    va_offset: g,
                    len: 3 * g,
                    section: Arc::clone(&sec),
                    section_offset: g as u64,
                };
                let run_b = PhysicalMapping {
                    va_offset: 5 * g,
                    len: 2 * g,
                    section: Arc::clone(&sec),
                    section_offset: (5 * g) as u64,
                };
                mem.map_physical_runs(&region, g, 3 * g, &[run_a]).unwrap();
                mem.map_physical_runs(&region, 5 * g, 2 * g, &[run_b])
                    .unwrap();
            } else {
                let split_a = [
                    PhysicalMapping {
                        va_offset: g,
                        len: g,
                        section: Arc::clone(&sec),
                        section_offset: (2 * g) as u64,
                    },
                    PhysicalMapping {
                        va_offset: 3 * g,
                        len: g,
                        section: Arc::clone(&sec),
                        section_offset: g as u64,
                    },
                ];
                mem.map_physical_runs(&region, g, 3 * g, &split_a).unwrap();
                let split_b = [PhysicalMapping {
                    va_offset: 6 * g,
                    len: g,
                    section: Arc::clone(&sec),
                    section_offset: (5 * g) as u64,
                }];
                mem.map_physical_runs(&region, 5 * g, 2 * g, &split_b)
                    .unwrap();
            }

            // Exercise single-page unmap/remap immediately next to untouched pages 0, 4, and 7.
            for &slot in &[1usize, 3, 6] {
                mem.unmap_physical(&region, slot * g, g).unwrap();
                let single = PhysicalMapping {
                    va_offset: slot * g,
                    len: g,
                    section: Arc::clone(&sec),
                    section_offset: (slot * g) as u64,
                };
                mem.map_physical_runs(&region, slot * g, g, &[single])
                    .unwrap();
            }
        }

        stop.store(true, Ordering::Relaxed);
        for handle in readers {
            handle.join().expect("reader thread should never fault");
        }
        assert!(total_reads.load(Ordering::Relaxed) > 0);

        // SAFETY: pages 0, 4, and 7 remain mapped with their original sentinels.
        unsafe {
            assert_eq!(std::ptr::read_volatile(addr0 as *const u64), SENTINEL_0);
            assert_eq!(std::ptr::read_volatile(addr4 as *const u64), SENTINEL_4);
            assert_eq!(std::ptr::read_volatile(addr7 as *const u64), SENTINEL_7);
        }

        mem.free(region).unwrap();
    }

    #[test]
    fn physical_identical_remap_preserves_live_concurrent_reader() {
        use std::sync::Barrier;
        use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
        use std::thread;

        let mem = default_memory();
        let g = ALLOCATION_GRANULARITY;
        let sec = Arc::new(PhysicalSection::allocate(3 * g).unwrap());
        let region = mem.reserve_physical_at(None, 2 * g, g).unwrap();

        let initial = PhysicalMapping {
            va_offset: 0,
            len: 2 * g,
            section: Arc::clone(&sec),
            section_offset: 0,
        };
        mem.map_physical_runs(&region, 0, 2 * g, &[initial])
            .unwrap();

        const SENTINEL_0: u64 = 0x1122_3344_5566_7788;
        let addr0 = region.base();
        // SAFETY: page 0 is mapped RW at a 64 KiB-aligned address.
        unsafe {
            std::ptr::write_volatile(addr0 as *mut u64, SENTINEL_0);
        }
        sec.write_at(g, &[0xAA]).unwrap();
        sec.write_at(2 * g, &[0xBB]).unwrap();

        let started = Arc::new(Barrier::new(3));
        let stop = Arc::new(AtomicBool::new(false));
        let total_reads = Arc::new(AtomicU64::new(0));

        let mut readers = Vec::new();
        for _ in 0..2 {
            let started = Arc::clone(&started);
            let stop = Arc::clone(&stop);
            let total_reads = Arc::clone(&total_reads);
            readers.push(thread::spawn(move || {
                started.wait();
                let mut local_reads = 0u64;
                while !stop.load(Ordering::Relaxed) || local_reads == 0 {
                    // SAFETY: page 0's mapping `(sec, 0)` stays identical across every remap.
                    let v0 = unsafe { std::ptr::read_volatile(addr0 as *const u64) };
                    assert_eq!(v0, SENTINEL_0);
                    local_reads += 1;
                    if (local_reads & 0x3FF) == 0 {
                        total_reads.fetch_add(1024, Ordering::Relaxed);
                    }
                }
                total_reads.fetch_add(local_reads & 0x3FF, Ordering::Relaxed);
            }));
        }

        started.wait();
        for iter in 0..250usize {
            match iter % 3 {
                0 => {
                    // Keep page 0 identical while switching page 1 to `sec[2*64K]`.
                    let runs = [
                        PhysicalMapping {
                            va_offset: 0,
                            len: g,
                            section: Arc::clone(&sec),
                            section_offset: 0,
                        },
                        PhysicalMapping {
                            va_offset: g,
                            len: g,
                            section: Arc::clone(&sec),
                            section_offset: (2 * g) as u64,
                        },
                    ];
                    mem.map_physical_runs(&region, 0, 2 * g, &runs).unwrap();
                }
                1 => {
                    // Keep page 0 identical while leaving page 1 as an uncovered gap.
                    let runs = [PhysicalMapping {
                        va_offset: 0,
                        len: g,
                        section: Arc::clone(&sec),
                        section_offset: 0,
                    }];
                    mem.map_physical_runs(&region, 0, 2 * g, &runs).unwrap();
                }
                _ => {
                    // Re-issue a coalesced 2-page run where page 0 still maps `(sec, 0)`.
                    let coalesced = [PhysicalMapping {
                        va_offset: 0,
                        len: 2 * g,
                        section: Arc::clone(&sec),
                        section_offset: 0,
                    }];
                    mem.map_physical_runs(&region, 0, 2 * g, &coalesced)
                        .unwrap();
                }
            }
        }

        stop.store(true, Ordering::Relaxed);
        for handle in readers {
            handle
                .join()
                .expect("reader thread should never fault on identical remap");
        }
        assert!(total_reads.load(Ordering::Relaxed) > 0);

        // Final iteration is `249 % 3 == 0`: page 0 still holds `SENTINEL_0`, page 1 maps `sec[2*64K]`.
        // SAFETY: both pages are mapped RW after the final iteration.
        unsafe {
            assert_eq!(std::ptr::read_volatile(addr0 as *const u64), SENTINEL_0);
            assert_eq!(*region.as_ptr().add(g), 0xBB);
        }

        mem.free(region).unwrap();
    }

    #[test]
    fn physical_cross_view_protect_commit_and_decommit() {
        use crate::memory::MemoryProtection;

        let mem = default_memory();
        let g = ALLOCATION_GRANULARITY;
        let page = mem.page_size();
        let total = 3 * g;
        let sec = Arc::new(PhysicalSection::allocate(total).unwrap());
        let region = mem.reserve_physical_at(None, total, g).unwrap();

        // Map a 3 x 64 KiB contiguous physical run (backed by 3 separate 64 KiB views on Windows).
        let run = PhysicalMapping {
            va_offset: 0,
            len: total,
            section: Arc::clone(&sec),
            section_offset: 0,
        };
        mem.map_physical_runs(&region, 0, total, &[run]).unwrap();

        // SAFETY: all 3 mapped views are RW.
        unsafe {
            *region.as_mut_ptr() = 0x11;
            *region.as_mut_ptr().add(page) = 0x22;
            *region.as_mut_ptr().add(g) = 0x33;
            *region.as_mut_ptr().add(2 * g) = 0x44;
            if page < g {
                *region.as_mut_ptr().add(g + page) = 0x55;
                *region.as_mut_ptr().add(2 * g + page) = 0x66;
            }
        }

        // Cross-view `protect` spanning all 3 views (`[page, page + 2 * 64K)`).
        mem.protect(&region, page, 2 * g, MemoryProtection::ReadOnly)
            .unwrap();
        // SAFETY: every offset remains readable after ReadOnly protection.
        unsafe {
            assert_eq!(*region.as_ptr(), 0x11);
            assert_eq!(*region.as_ptr().add(page), 0x22);
            assert_eq!(*region.as_ptr().add(g), 0x33);
            assert_eq!(*region.as_ptr().add(2 * g), 0x44);
            if page < g {
                assert_eq!(*region.as_ptr().add(g + page), 0x55);
                assert_eq!(*region.as_ptr().add(2 * g + page), 0x66);
            }
        }

        // Cross-view `protect` back to ReadWrite and verify writes succeed across all 3 views.
        mem.protect(&region, page, 2 * g, MemoryProtection::ReadWrite)
            .unwrap();
        // SAFETY: `[page, page + 2 * 64K)` is RW again.
        unsafe {
            *region.as_mut_ptr().add(page) = 0xA2;
            *region.as_mut_ptr().add(g) = 0xA3;
            *region.as_mut_ptr().add(2 * g) = 0xA4;
            assert_eq!(*region.as_ptr(), 0x11);
            assert_eq!(*region.as_ptr().add(page), 0xA2);
            assert_eq!(*region.as_ptr().add(g), 0xA3);
            assert_eq!(*region.as_ptr().add(2 * g), 0xA4);
            if page < g {
                assert_eq!(*region.as_ptr().add(2 * g + page), 0x66);
            }
        }

        if page < g {
            // Sub-64 KiB `decommit` straddling the boundary between view 0 and view 1.
            mem.decommit(&region, g - page, 2 * page).unwrap();
            // Untouched neighbor pages in views 0, 1, and 2 must remain intact.
            // SAFETY: offsets `0`, `g + page`, and `2 * g` lie outside `[g - page, g + page)`.
            unsafe {
                assert_eq!(*region.as_ptr(), 0x11);
                assert_eq!(*region.as_ptr().add(g + page), 0x55);
                assert_eq!(*region.as_ptr().add(2 * g), 0xA4);
            }
            // Cross-boundary `commit` restores RW access across both views cleanly.
            mem.commit(&region, g - page, 2 * page, MemoryProtection::ReadWrite)
                .unwrap();
            // SAFETY: `[g - page, g + page)` is RW again.
            unsafe {
                *region.as_mut_ptr().add(g - page) = 0xB1;
                *region.as_mut_ptr().add(g) = 0xB2;
                assert_eq!(*region.as_ptr().add(g - page), 0xB1);
                assert_eq!(*region.as_ptr().add(g), 0xB2);
            }
        }
        mem.free(region).unwrap();

        // Exercise cross-boundary `commit`, `protect`, and sub-64 KiB `decommit` on private blocks
        // inside a placeholder reservation.
        let priv_region = mem.reserve_physical_at(None, total, g).unwrap();
        mem.commit(&priv_region, page, 2 * g, MemoryProtection::ReadWrite)
            .unwrap();
        // SAFETY: `[page, page + 2 * g)` is committed RW across 3 private 64 KiB blocks.
        unsafe {
            *priv_region.as_mut_ptr().add(page) = 0xC1;
            *priv_region.as_mut_ptr().add(g) = 0xC2;
            *priv_region.as_mut_ptr().add(2 * g) = 0xC3;
            if page < g {
                *priv_region.as_mut_ptr().add(g + page) = 0xC4;
            }
        }
        mem.protect(&priv_region, page, 2 * g, MemoryProtection::ReadOnly)
            .unwrap();
        // SAFETY: `[page, page + 2 * g)` is readable.
        unsafe {
            assert_eq!(*priv_region.as_ptr().add(page), 0xC1);
            assert_eq!(*priv_region.as_ptr().add(g), 0xC2);
            assert_eq!(*priv_region.as_ptr().add(2 * g), 0xC3);
        }
        mem.protect(&priv_region, page, 2 * g, MemoryProtection::ReadWrite)
            .unwrap();
        if page < g {
            mem.decommit(&priv_region, g - page, 2 * page).unwrap();
            // SAFETY: offsets `page`, `g + page`, and `2 * g` lie outside `[g - page, g + page)`.
            unsafe {
                assert_eq!(*priv_region.as_ptr().add(page), 0xC1);
                assert_eq!(*priv_region.as_ptr().add(g + page), 0xC4);
                assert_eq!(*priv_region.as_ptr().add(2 * g), 0xC3);
            }
            mem.commit(
                &priv_region,
                g - page,
                2 * page,
                MemoryProtection::ReadWrite,
            )
            .unwrap();
            // SAFETY: `[g - page, g + page)` is RW again.
            unsafe {
                *priv_region.as_mut_ptr().add(g - page) = 0xD1;
                *priv_region.as_mut_ptr().add(g) = 0xD2;
                assert_eq!(*priv_region.as_ptr().add(g - page), 0xD1);
                assert_eq!(*priv_region.as_ptr().add(g), 0xD2);
            }
        }
        mem.free(priv_region).unwrap();
    }

    #[test]
    fn physical_private_block_partial_replacement_preserves_neighbor() {
        use std::sync::Barrier;
        use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
        use std::thread;

        use crate::memory::MemoryProtection;

        let mem = default_memory();
        let g = ALLOCATION_GRANULARITY;
        let region = mem.reserve_physical_at(None, 2 * g, g).unwrap();

        // Commit a 2 x 64 KiB private range in a single call.
        mem.commit(&region, 0, 2 * g, MemoryProtection::ReadWrite)
            .unwrap();

        const SENTINEL_PRIV: u64 = 0xDEAD_BEEF_CAFE_0123;
        const SENTINEL_PHYS: u64 = 0x0123_4567_89AB_CDEF;
        let addr0 = region.base();
        let addr1 = region.base() + g;

        // SAFETY: both 64 KiB pages are privately committed RW.
        unsafe {
            std::ptr::write_volatile(addr0 as *mut u64, SENTINEL_PRIV);
            std::ptr::write_volatile(addr1 as *mut u64, 0x9999_9999_9999_9999);
        }

        let sec = Arc::new(PhysicalSection::allocate(g).unwrap());
        sec.write_at(0, &SENTINEL_PHYS.to_le_bytes()).unwrap();

        let started = Arc::new(Barrier::new(2));
        let stop = Arc::new(AtomicBool::new(false));
        let reads = Arc::new(AtomicU64::new(0));
        let reader = {
            let started = Arc::clone(&started);
            let stop = Arc::clone(&stop);
            let reads = Arc::clone(&reads);
            thread::spawn(move || {
                started.wait();
                let mut local = 0u64;
                while !stop.load(Ordering::Relaxed) || local == 0 {
                    // SAFETY: page 0's private block must remain live and untouched while page 1
                    // is replaced with a physical section view.
                    let v = unsafe { std::ptr::read_volatile(addr0 as *const u64) };
                    assert_eq!(v, SENTINEL_PRIV);
                    local += 1;
                    if (local & 0x3FF) == 0 {
                        reads.fetch_add(1024, Ordering::Relaxed);
                    }
                }
                reads.fetch_add(local & 0x3FF, Ordering::Relaxed);
            })
        };

        started.wait();
        let run_p1 = PhysicalMapping {
            va_offset: g,
            len: g,
            section: Arc::clone(&sec),
            section_offset: 0,
        };
        for _ in 0..32 {
            mem.map_physical_runs(&region, g, g, std::slice::from_ref(&run_p1))
                .unwrap();
            mem.unmap_physical(&region, g, g).unwrap();
        }
        mem.map_physical_runs(&region, g, g, &[run_p1]).unwrap();

        stop.store(true, Ordering::Relaxed);
        reader
            .join()
            .expect("private page 0 reader should never fault");
        assert!(reads.load(Ordering::Relaxed) > 0);

        // Verify page 0 kept its private data and page 1 aliases `sec` cleanly.
        // SAFETY: page 0 is private RW and page 1 is mapped RW to `sec[0..64K)`.
        unsafe {
            assert_eq!(std::ptr::read_volatile(addr0 as *const u64), SENTINEL_PRIV);
            assert_eq!(std::ptr::read_volatile(addr1 as *const u64), SENTINEL_PHYS);
            let updated: u64 = 0xFEDC_BA98_7654_3210;
            std::ptr::write_volatile(addr1 as *mut u64, updated);
            let mut host_bytes = [0u8; 8];
            sec.read_at(0, &mut host_bytes).unwrap();
            assert_eq!(u64::from_le_bytes(host_bytes), updated);
            assert_eq!(std::ptr::read_volatile(addr0 as *const u64), SENTINEL_PRIV);
        }

        mem.free(region).unwrap();
    }
}
