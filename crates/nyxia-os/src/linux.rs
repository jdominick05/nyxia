//! Linux (`libc`) implementations of [`HostMemory`], [`PageWatch`], and [`HostClock`].

use std::ffi::c_void;
use std::time::Duration;

use crate::clock::HostClock;
use crate::error::{OsError, OsResult};
use crate::memory::{
    ALLOCATION_GRANULARITY, HostMemory, MemoryProtection, VirtualRegion, validate_reserve_args,
    validate_subrange,
};
use crate::watch::{PageWatch, WatchCallback, WatchHandle};

fn query_page_size() -> usize {
    // SAFETY: `sysconf(_SC_PAGESIZE)` is always safe to call.
    let ps = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if ps <= 0 { 4096 } else { ps as usize }
}

fn to_posix_prot(prot: MemoryProtection) -> i32 {
    match prot {
        MemoryProtection::NoAccess => libc::PROT_NONE,
        MemoryProtection::ReadOnly => libc::PROT_READ,
        MemoryProtection::ReadWrite => libc::PROT_READ | libc::PROT_WRITE,
        MemoryProtection::Execute => libc::PROT_EXEC,
        MemoryProtection::ExecuteRead => libc::PROT_READ | libc::PROT_EXEC,
        MemoryProtection::ExecuteReadWrite => libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
    }
}

/// Linux `mmap` / `mprotect` / `munmap` [`HostMemory`] backend.
#[derive(Debug)]
pub struct LinuxMemory {
    page_size: usize,
}

impl LinuxMemory {
    /// Create a [`LinuxMemory`] instance querying `_SC_PAGESIZE`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            page_size: query_page_size(),
        }
    }

    fn reserve_internal(
        &self,
        size: usize,
        alignment: usize,
        write_watch: bool,
    ) -> OsResult<VirtualRegion> {
        let align = validate_reserve_args(size, alignment)?;
        let total = size
            .checked_add(align)
            .ok_or(OsError::InvalidArgument("size + alignment overflow"))?;

        // SAFETY: anonymous private `PROT_NONE` reservation.
        let raw = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                total,
                libc::PROT_NONE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if raw == libc::MAP_FAILED {
            return Err(OsError::OutOfMemory);
        }

        let raw_addr = raw as usize;
        let aligned = (raw_addr + align - 1) & !(align - 1);
        let prefix = aligned - raw_addr;
        if prefix > 0 {
            // SAFETY: unmapping unused unaligned leading bytes of our own mmap.
            unsafe { libc::munmap(raw, prefix) };
        }
        let suffix_addr = aligned + size;
        let suffix = (raw_addr + total) - suffix_addr;
        if suffix > 0 {
            // SAFETY: unmapping unused trailing bytes of our own mmap.
            unsafe { libc::munmap(suffix_addr as *mut c_void, suffix) };
        }

        Ok(VirtualRegion::from_raw(aligned, size, write_watch))
    }
}

impl Default for LinuxMemory {
    fn default() -> Self {
        Self::new()
    }
}

impl HostMemory for LinuxMemory {
    fn page_size(&self) -> usize {
        self.page_size
    }

    fn allocation_granularity(&self) -> usize {
        ALLOCATION_GRANULARITY
    }

    fn reserve(&self, size: usize, alignment: usize) -> OsResult<VirtualRegion> {
        self.reserve_internal(size, alignment, false)
    }

    fn reserve_at(
        &self,
        preferred_base: Option<usize>,
        size: usize,
        alignment: usize,
    ) -> OsResult<VirtualRegion> {
        let align = validate_reserve_args(size, alignment)?;
        if let Some(hint) = preferred_base
            && hint != 0
            && hint.is_multiple_of(align)
        {
            // SAFETY: hint-only anonymous PROT_NONE mmap without MAP_FIXED; never overwrites existing mappings.
            let raw = unsafe {
                libc::mmap(
                    hint as *mut c_void,
                    size,
                    libc::PROT_NONE,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                    -1,
                    0,
                )
            };
            if raw != libc::MAP_FAILED {
                let addr = raw as usize;
                if addr.is_multiple_of(align) {
                    return Ok(VirtualRegion::from_raw(addr, size, false));
                }
                // SAFETY: `raw` is a fresh anonymous mapping of `size` bytes that did not satisfy `align`.
                unsafe { libc::munmap(raw, size) };
            }
        }
        self.reserve(size, alignment)
    }

    fn reserve_watched(&self, size: usize, alignment: usize) -> OsResult<VirtualRegion> {
        self.reserve_internal(size, alignment, false)
    }

    fn commit(
        &self,
        region: &VirtualRegion,
        offset: usize,
        size: usize,
        prot: MemoryProtection,
    ) -> OsResult<()> {
        let addr = validate_subrange(region, offset, size, self.page_size)?;
        // SAFETY: `addr..addr+size` lies strictly inside `region`.
        let rc = unsafe { libc::mprotect(addr as *mut c_void, size, to_posix_prot(prot)) };
        if rc != 0 {
            return Err(OsError::Io(std::io::Error::last_os_error()));
        }
        Ok(())
    }

    fn decommit(&self, region: &VirtualRegion, offset: usize, size: usize) -> OsResult<()> {
        let addr = validate_subrange(region, offset, size, self.page_size)?;
        // SAFETY: `addr..addr+size` lies strictly inside `region`.
        let rc_prot = unsafe { libc::mprotect(addr as *mut c_void, size, libc::PROT_NONE) };
        if rc_prot != 0 {
            return Err(OsError::Io(std::io::Error::last_os_error()));
        }
        // SAFETY: release physical backing pages while retaining virtual address range.
        let rc_adv = unsafe { libc::madvise(addr as *mut c_void, size, libc::MADV_DONTNEED) };
        if rc_adv != 0 {
            return Err(OsError::Io(std::io::Error::last_os_error()));
        }
        Ok(())
    }

    fn protect(
        &self,
        region: &VirtualRegion,
        offset: usize,
        size: usize,
        prot: MemoryProtection,
    ) -> OsResult<()> {
        let addr = validate_subrange(region, offset, size, self.page_size)?;
        // SAFETY: `addr..addr+size` lies strictly inside `region`.
        let rc = unsafe { libc::mprotect(addr as *mut c_void, size, to_posix_prot(prot)) };
        if rc != 0 {
            return Err(OsError::Io(std::io::Error::last_os_error()));
        }
        Ok(())
    }

    fn free(&self, region: VirtualRegion) -> OsResult<()> {
        if region.base() == 0 || region.size() == 0 {
            return Err(OsError::InvalidAddress);
        }
        // SAFETY: `region` owns the exact `mmap` range `[base, base + size)`.
        let rc = unsafe { libc::munmap(region.base() as *mut c_void, region.size()) };
        if rc != 0 {
            return Err(OsError::Io(std::io::Error::last_os_error()));
        }
        Ok(())
    }
}

/// Linux [`PageWatch`] stub (`userfaultfd` design target for Slice 2+).
///
/// ## `userfaultfd` Design Notes (Slice 2+)
///
/// On Linux kernels `>= 5.7`, write-protection page tracking mirrors Windows
/// `MEM_WRITE_WATCH` without `SIGSEGV` signal-handler overhead via
/// `userfaultfd(O_CLOEXEC | O_NONBLOCK)` + `UFFDIO_REGISTER_MODE_WP`:
/// 1. Register `[base, base + size)` with `UFFDIO_REGISTER` in `MODE_WP`.
/// 2. Arm dirty tracking via `UFFDIO_WRITEPROTECT` (`UFFDIO_WRITEPROTECT_MODE_WP`).
/// 3. On write fault, a dedicated fault-handler thread or `poll_dirty_pages`
///    records the faulting page base address, invokes the optional `WatchCallback`,
///    and unprotects the page (`mode = 0`).
/// 4. Fallback for restricted `vm.unprivileged_userfaultfd = 0` environments:
///    `mprotect(PROT_READ)` + thread-safe `SA_SIGINFO` `SIGSEGV` trap handler.
#[derive(Debug, Default)]
pub struct LinuxPageWatch;

impl LinuxPageWatch {
    /// Construct a [`LinuxPageWatch`] stub.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl PageWatch for LinuxPageWatch {
    fn register_watch(
        &self,
        _region: &VirtualRegion,
        _callback: Option<WatchCallback>,
    ) -> OsResult<WatchHandle> {
        Err(OsError::Unsupported(
            "userfaultfd page watch is planned for Slice 2+",
        ))
    }

    fn poll_dirty_pages(&self, _handle: &WatchHandle, _reset: bool) -> OsResult<Vec<usize>> {
        Err(OsError::Unsupported(
            "userfaultfd page watch is planned for Slice 2+",
        ))
    }

    fn reset_dirty_pages(&self, _handle: &WatchHandle) -> OsResult<()> {
        Err(OsError::Unsupported(
            "userfaultfd page watch is planned for Slice 2+",
        ))
    }

    fn unregister_watch(&self, _handle: WatchHandle) -> OsResult<()> {
        Err(OsError::Unsupported(
            "userfaultfd page watch is planned for Slice 2+",
        ))
    }
}

/// Linux `clock_gettime(CLOCK_MONOTONIC)` [`HostClock`] backend.
#[derive(Debug, Default, Clone, Copy)]
pub struct LinuxClock;

impl LinuxClock {
    /// Construct a [`LinuxClock`] instance.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl HostClock for LinuxClock {
    fn now_ticks(&self) -> u64 {
        let mut ts = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        // SAFETY: `ts` is valid stack storage for `CLOCK_MONOTONIC`.
        let rc = unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
        if rc != 0 {
            return 0;
        }
        (ts.tv_sec.max(0) as u64)
            .saturating_mul(1_000_000_000)
            .saturating_add(ts.tv_nsec.max(0) as u64)
    }

    fn frequency_hz(&self) -> u64 {
        1_000_000_000
    }

    fn sleep(&self, duration: Duration) {
        std::thread::sleep(duration);
    }
}
