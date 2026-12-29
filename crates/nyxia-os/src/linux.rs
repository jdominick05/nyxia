//! Linux (`libc`) implementations of [`HostMemory`], [`PageWatch`], and [`HostClock`].

use std::ffi::c_void;
#[cfg(target_pointer_width = "64")]
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use crate::clock::HostClock;
use crate::error::{OsError, OsResult};
use crate::library::{
    LibraryLoadError, LoadedLibrary, SignedLibraryLoader, UnsupportedSignedLibraryLoader,
};
use crate::memory::{
    ALLOCATION_GRANULARITY, HostMemory, MemoryProtection, PhysicalMapping, VirtualRegion,
    uncovered_physical_gaps, validate_physical_runs, validate_reserve_args, validate_subrange,
};
use crate::watch::{PageWatch, WatchCallback, WatchHandle};

/// Exclusive 40-bit GPU virtual address ceiling (`1 TiB`) on 64-bit Linux.
///
/// Guest virtual reservations must satisfy `base + size <= GUEST_GPU_VA_CEILING` so every
/// guest byte address has bits `[63:40] == 0`, matching the Windows backend and preserving
/// Gantry's 48-bit BDA invariant even on LA57 Linux kernels.
#[cfg(target_pointer_width = "64")]
const GUEST_GPU_VA_CEILING: usize = 1usize << 40;

/// Lower wrap-around floor (`4 GiB`) for downward Linux guest VA hint stepping, staying well
/// above typical low-memory PIE/heap mappings and `vm.mmap_min_addr`.
#[cfg(target_pointer_width = "64")]
const GUEST_GPU_VA_FLOOR: usize = 0x0000_0001_0000_0000;

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!((GUEST_GPU_VA_CEILING & (ALLOCATION_GRANULARITY - 1)) == 0);
    assert!(GUEST_GPU_VA_FLOOR < GUEST_GPU_VA_CEILING);
};

#[cfg(target_pointer_width = "64")]
static NEXT_LINUX_VA_HINT: AtomicUsize = AtomicUsize::new(GUEST_GPU_VA_CEILING);

fn is_within_guest_va_limit(base: usize, size: usize) -> bool {
    #[cfg(target_pointer_width = "64")]
    {
        base.checked_add(size)
            .is_some_and(|end| end <= GUEST_GPU_VA_CEILING)
    }
    #[cfg(not(target_pointer_width = "64"))]
    {
        base.checked_add(size).is_some()
    }
}

#[cfg(target_pointer_width = "64")]
fn compute_below_ceiling_hint(cursor: usize, total: usize, align: usize) -> Option<usize> {
    if align == 0 || !align.is_power_of_two() || align >= GUEST_GPU_VA_CEILING {
        return None;
    }
    if total == 0 || total > GUEST_GPU_VA_CEILING {
        return None;
    }
    let ceiling = cursor.min(GUEST_GPU_VA_CEILING);
    let start = ceiling.checked_sub(total)?;
    let hint = start & !(align - 1);
    (hint != 0).then_some(hint)
}

#[cfg(target_pointer_width = "64")]
fn reserve_bounded_64(size: usize, align: usize, total: usize) -> OsResult<usize> {
    // Any non-zero `align`-aligned reservation `[base, base + size)` below `GUEST_GPU_VA_CEILING`
    // requires `base >= align` and therefore `total = size + align <= GUEST_GPU_VA_CEILING`.
    if align >= GUEST_GPU_VA_CEILING || total > GUEST_GPU_VA_CEILING {
        return Err(OsError::OutOfMemory);
    }

    const MAX_ATTEMPTS: usize = 64;
    let mut stride = total.max(align);
    let mut cursor = NEXT_LINUX_VA_HINT
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
            let base = if cur > GUEST_GPU_VA_CEILING || cur <= GUEST_GPU_VA_FLOOR {
                GUEST_GPU_VA_CEILING
            } else {
                cur
            };
            let next = compute_below_ceiling_hint(base, total, align)
                .filter(|&h| h > GUEST_GPU_VA_FLOOR)
                .unwrap_or(GUEST_GPU_VA_CEILING);
            Some(next)
        })
        .unwrap_or(GUEST_GPU_VA_CEILING);

    for attempt in 0..MAX_ATTEMPTS {
        let Some(hint) = compute_below_ceiling_hint(cursor, total, align).or_else(|| {
            cursor = GUEST_GPU_VA_CEILING;
            compute_below_ceiling_hint(cursor, total, align)
        }) else {
            return Err(OsError::OutOfMemory);
        };

        // SAFETY: hint-only anonymous private `PROT_NONE` reservation without `MAP_FIXED`;
        // never overwrites existing mappings.
        let raw = unsafe {
            libc::mmap(
                hint as *mut c_void,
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
        if is_within_guest_va_limit(aligned, size) {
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
            return Ok(aligned);
        }

        // Hint collided and kernel fell back above the 40-bit ceiling: unmap and probe lower.
        // SAFETY: `raw` was just returned by `mmap(..., total, ...)`.
        unsafe { libc::munmap(raw, total) };

        let step = if attempt == 0 {
            stride
        } else {
            stride = stride.saturating_mul(2).min(GUEST_GPU_VA_CEILING / 16);
            stride
        };
        cursor = hint.saturating_sub(step);
        if cursor <= GUEST_GPU_VA_FLOOR {
            cursor = GUEST_GPU_VA_CEILING;
        }
    }

    Err(OsError::OutOfMemory)
}

/// Linux `memfd_create`-backed anonymous shared memory section with a linear RW view.
#[derive(Debug)]
pub(crate) struct LinuxPhysicalSection {
    fd: libc::c_int,
    view: *mut u8,
    size: usize,
}

// SAFETY: The memfd file descriptor and MAP_SHARED linear view are process-wide and safe
// to share across threads; callers synchronize conflicting byte accesses.
unsafe impl Send for LinuxPhysicalSection {}
unsafe impl Sync for LinuxPhysicalSection {}

impl LinuxPhysicalSection {
    pub(crate) fn allocate(size: usize) -> OsResult<Self> {
        let len_off = libc::off_t::try_from(size)
            .map_err(|_| OsError::InvalidArgument("physical section size overflows off_t"))?;
        // SAFETY: creating an anonymous close-on-exec memfd with a static NUL-terminated name.
        let fd = unsafe { libc::memfd_create(c"nyxia-phys".as_ptr(), libc::MFD_CLOEXEC) };
        if fd < 0 {
            return Err(OsError::Io(std::io::Error::last_os_error()));
        }
        // SAFETY: sizing our freshly created memfd to `size` bytes.
        if unsafe { libc::ftruncate(fd, len_off) } != 0 {
            let err = std::io::Error::last_os_error();
            // SAFETY: closing the fd we just opened before returning the error.
            unsafe { libc::close(fd) };
            return Err(OsError::Io(err));
        }
        // SAFETY: mapping the entire memfd as a shared read/write host linear view.
        let view = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                size,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd,
                0,
            )
        };
        if view == libc::MAP_FAILED {
            let err = std::io::Error::last_os_error();
            // SAFETY: closing the fd we just opened before returning the error.
            unsafe { libc::close(fd) };
            return Err(OsError::Io(err));
        }
        Ok(Self {
            fd,
            view: view.cast::<u8>(),
            size,
        })
    }

    pub(crate) fn view_ptr(&self) -> *mut u8 {
        self.view
    }

    pub(crate) fn fd(&self) -> libc::c_int {
        self.fd
    }
}

impl Drop for LinuxPhysicalSection {
    fn drop(&mut self) {
        if !self.view.is_null() && self.size > 0 {
            // SAFETY: `self.view` was returned by `mmap(..., self.size, ...)` in `allocate`.
            unsafe { libc::munmap(self.view.cast::<c_void>(), self.size) };
        }
        if self.fd >= 0 {
            // SAFETY: `self.fd` was returned by `memfd_create` in `allocate`.
            unsafe { libc::close(self.fd) };
        }
    }
}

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

        #[cfg(target_pointer_width = "64")]
        let aligned = reserve_bounded_64(size, align, total)?;

        #[cfg(not(target_pointer_width = "64"))]
        let aligned = {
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
            aligned
        };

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
            && is_within_guest_va_limit(hint, size)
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
                if addr.is_multiple_of(align) && is_within_guest_va_limit(addr, size) {
                    return Ok(VirtualRegion::from_raw(addr, size, false));
                }
                // SAFETY: `raw` is a fresh anonymous mapping of `size` bytes that did not satisfy
                // `align` or the 40-bit guest VA ceiling.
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

    fn reserve_physical_at(
        &self,
        preferred_base: Option<usize>,
        size: usize,
        alignment: usize,
    ) -> OsResult<VirtualRegion> {
        self.reserve_at(preferred_base, size, alignment)
    }

    fn map_physical_runs(
        &self,
        region: &VirtualRegion,
        offset: usize,
        len: usize,
        runs: &[PhysicalMapping],
    ) -> OsResult<()> {
        let _ = validate_physical_runs(region, offset, len, runs)?;

        // Unmap only uncovered gaps within `[offset, offset + len)` so covered pages are
        // replaced atomically in-place by `MAP_FIXED` without a transient `PROT_NONE` window.
        for (gap_offset, gap_len) in uncovered_physical_gaps(offset, len, runs)? {
            self.unmap_physical(region, gap_offset, gap_len)?;
        }

        for run in runs {
            let run_va = region
                .base()
                .checked_add(run.va_offset)
                .ok_or(OsError::InvalidAddress)?;
            let sec_off = libc::off_t::try_from(run.section_offset)
                .map_err(|_| OsError::InvalidArgument("section offset overflows off_t"))?;
            // SAFETY: `[run_va, run_va + run.len)` lies strictly inside `region` on
            // 64 KiB boundaries and `run.section_offset + run.len <= run.section.size()`.
            let mapped = unsafe {
                libc::mmap(
                    run_va as *mut c_void,
                    run.len,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_SHARED | libc::MAP_FIXED,
                    run.section.inner().fd(),
                    sec_off,
                )
            };
            if mapped == libc::MAP_FAILED {
                let err = std::io::Error::last_os_error();
                let _ = self.unmap_physical(region, offset, len);
                return Err(OsError::Io(err));
            }
        }
        Ok(())
    }

    fn unmap_physical(&self, region: &VirtualRegion, offset: usize, len: usize) -> OsResult<()> {
        let addr = validate_subrange(region, offset, len, ALLOCATION_GRANULARITY)?;
        // SAFETY: `[addr, addr + len)` lies strictly inside `region` on 64 KiB boundaries.
        // Replacing it with private anonymous PROT_NONE unmaps shared pages while preserving
        // the virtual reservation.
        let raw = unsafe {
            libc::mmap(
                addr as *mut c_void,
                len,
                libc::PROT_NONE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED,
                -1,
                0,
            )
        };
        if raw == libc::MAP_FAILED {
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

/// Linux fallback implementation of [`SignedLibraryLoader`].
///
/// AMD FidelityFX SDK 2.4 does not ship Linux runtime libraries, so this loader
/// validates path containment and returns
/// [`LibraryLoadError::UnsupportedPlatform`] for files inside the folder.
#[derive(Debug, Default, Clone, Copy)]
pub struct LinuxSignedLibraryLoader;

impl LinuxSignedLibraryLoader {
    /// Create a new Linux signed-library loader fallback.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl SignedLibraryLoader for LinuxSignedLibraryLoader {
    fn unsupported_platform(&self) -> Option<&'static str> {
        UnsupportedSignedLibraryLoader::new("Linux").unsupported_platform()
    }

    fn verify_in_dir(
        &self,
        allowed_dir: &std::path::Path,
        library_path: &std::path::Path,
        expected_signers: &[&str],
    ) -> Result<std::path::PathBuf, LibraryLoadError> {
        UnsupportedSignedLibraryLoader::new("Linux").verify_in_dir(
            allowed_dir,
            library_path,
            expected_signers,
        )
    }

    fn load_verified_in_dir(
        &self,
        allowed_dir: &std::path::Path,
        library_path: &std::path::Path,
        expected_signers: &[&str],
    ) -> Result<Box<dyn LoadedLibrary>, LibraryLoadError> {
        UnsupportedSignedLibraryLoader::new("Linux").load_verified_in_dir(
            allowed_dir,
            library_path,
            expected_signers,
        )
    }
}

#[cfg(all(test, target_pointer_width = "64"))]
mod tests {
    use crate::error::OsError;
    use crate::memory::{ALLOCATION_GRANULARITY, HostMemory, MemoryProtection, VirtualRegion};

    use super::{
        GUEST_GPU_VA_CEILING, LinuxMemory, compute_below_ceiling_hint, is_within_guest_va_limit,
    };

    fn assert_region_within_40bit_va(region: &VirtualRegion, expected_size: usize, align: usize) {
        let eff_align = if align == 0 {
            ALLOCATION_GRANULARITY
        } else {
            align
        };
        assert_ne!(region.base(), 0, "reservation base must be non-zero");
        assert_eq!(region.size(), expected_size);
        assert_eq!(
            region.base() % eff_align,
            0,
            "base {:#x} is not aligned to {eff_align:#x}",
            region.base()
        );
        let end = region
            .base()
            .checked_add(region.size())
            .expect("region base + size must not overflow");
        assert!(
            end <= GUEST_GPU_VA_CEILING,
            "reservation [{:#x}, {end:#x}) exceeds 40-bit GPU VA ceiling ({:#x})",
            region.base(),
            GUEST_GPU_VA_CEILING
        );
    }

    #[test]
    fn guest_va_limit_helper_checks_exact_40bit_boundaries() {
        let g = ALLOCATION_GRANULARITY;
        assert!(is_within_guest_va_limit(g, g));
        assert!(is_within_guest_va_limit(GUEST_GPU_VA_CEILING - g, g));
        assert!(!is_within_guest_va_limit(GUEST_GPU_VA_CEILING - g, 2 * g));
        assert!(!is_within_guest_va_limit(GUEST_GPU_VA_CEILING, g));
        assert!(!is_within_guest_va_limit(GUEST_GPU_VA_CEILING + g, g));
        assert!(!is_within_guest_va_limit(usize::MAX - (g - 1), 2 * g));
    }

    #[test]
    fn below_ceiling_hint_respects_alignment_and_bounds() {
        let g = ALLOCATION_GRANULARITY;
        let align_2m = 2 * 1024 * 1024;

        let h1 = compute_below_ceiling_hint(GUEST_GPU_VA_CEILING, 2 * g, g).unwrap();
        assert_eq!(h1 % g, 0);
        assert!(h1 + 2 * g <= GUEST_GPU_VA_CEILING);

        let h2 = compute_below_ceiling_hint(GUEST_GPU_VA_CEILING, 3 * align_2m, align_2m).unwrap();
        assert_eq!(h2 % align_2m, 0);
        assert!(h2 + 3 * align_2m <= GUEST_GPU_VA_CEILING);

        assert_eq!(
            compute_below_ceiling_hint(GUEST_GPU_VA_CEILING, GUEST_GPU_VA_CEILING, g),
            None
        );
        assert_eq!(
            compute_below_ceiling_hint(GUEST_GPU_VA_CEILING, g, GUEST_GPU_VA_CEILING),
            None
        );
    }

    #[test]
    fn linux_reservations_and_hints_enforce_40bit_va_ceiling() {
        let mem = LinuxMemory::new();
        let g = ALLOCATION_GRANULARITY;
        let align_2m = 2 * 1024 * 1024;
        let align_4m = 4 * 1024 * 1024;

        // Hold multiple concurrent reservations across alignments to exercise cursor stepping.
        let mut live = Vec::new();
        for &(size, align) in &[
            (g, 0),
            (4 * g, g),
            (g, align_2m),
            (align_2m, align_2m),
            (g, align_4m),
            (align_4m, align_4m),
        ] {
            let r = mem.reserve(size, align).unwrap();
            assert_region_within_40bit_va(&r, size, align);
            mem.commit(&r, 0, mem.page_size(), MemoryProtection::ReadWrite)
                .unwrap();
            // SAFETY: first page of `r` was just committed ReadWrite.
            unsafe {
                *r.as_mut_ptr() = 0x5A;
                assert_eq!(*r.as_ptr(), 0x5A);
            }
            live.push(r);
        }

        // Above-ceiling or straddling hints must fall through to bounded below-40-bit reserve.
        for &hint in &[
            GUEST_GPU_VA_CEILING,
            GUEST_GPU_VA_CEILING + 0x0000_00C7_0000_0000,
            GUEST_GPU_VA_CEILING - g,
        ] {
            let r = mem.reserve_at(Some(hint), 2 * g, g).unwrap();
            assert_region_within_40bit_va(&r, 2 * g, g);
            assert_ne!(r.base(), hint);
            mem.free(r).unwrap();
        }

        // Impossible below-40-bit requests must fail closed with OutOfMemory.
        assert!(matches!(
            mem.reserve(g, GUEST_GPU_VA_CEILING),
            Err(OsError::OutOfMemory)
        ));
        assert!(matches!(
            mem.reserve(GUEST_GPU_VA_CEILING, g),
            Err(OsError::OutOfMemory)
        ));

        for r in live {
            mem.free(r).unwrap();
        }
    }
}
