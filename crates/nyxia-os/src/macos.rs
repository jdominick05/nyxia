//! macOS/Darwin (`libc`) implementations of [`HostMemory`], [`PageWatch`], and [`HostClock`].
//!
//! # Host page size and 4 KiB guest compatibility
//!
//! macOS on Apple Silicon uses 16 KiB host pages (`sysconf(_SC_PAGESIZE) == 16384`),
//! while guest allocations commonly assume 4 KiB pages. [`DarwinMemory`] reports the
//! host page size from [`HostMemory::page_size`] and validates every commit, protect,
//! and decommit subrange against that granularity. Sub-host-page ranges (for example a
//! 4 KiB request on a 16 KiB host) are rejected with [`OsError::InvalidArgument`]
//! before any OS call, and no range is silently rounded up or down; a whole-host-page
//! operation can therefore never change a neighboring guest page that shares the same
//! host page. Reservation granularity and alignment remain 64 KiB
//! ([`ALLOCATION_GRANULARITY`]).
//!
//! # Executable memory, W^X, and `MAP_JIT`
//!
//! Reservations use plain `MAP_PRIVATE | MAP_ANON` `PROT_NONE` mappings; `MAP_JIT` is a
//! creation-time flag and is not applied to ordinary data reservations. `commit` and
//! `protect` translate [`MemoryProtection`] variants to `mprotect` bits. When macOS
//! code-signing or hardened-runtime W^X policy denies executable protection
//! (`EACCES`, `EPERM`, or `ENOTSUP`), [`DarwinMemory`] returns
//! [`OsError::Unsupported`] and never downgrades or reports success. In a non-hardened
//! development binary `ExecuteRead` may succeed on some configurations, while
//! `ExecuteReadWrite` is expected to be refused on Apple Silicon hardened
//! configurations and possibly in general for unsigned executable pages.
//!
//! Guest code execution on macOS (PE loader `ExecuteRead` sections, XMem, generated
//! code) needs a follow-up executable-memory capability built around `MAP_JIT`
//! reservations, the `com.apple.security.cs.allow-jit` entitlement for app bundles,
//! and per-thread `pthread_jit_write_protect_np` toggles around writes and before
//! execution. This module does not fake that support.
//!
//! On Apple Silicon, a non-`MAP_JIT` anonymous page may accept
//! `mprotect(PROT_EXEC)` / `ExecuteRead` successfully (`Ok(())`) while the first
//! execution attempt is still terminated by code-signing/W^X policy. Therefore
//! `Ok(())` from `commit` or `protect` does not guarantee that the page is
//! executable without the follow-up `MAP_JIT` capability.
//!
//! # Decommit on Darwin
//!
//! Decommit replaces the validated host-page-aligned subrange with a fresh
//! anonymous `PROT_NONE` mapping via `mmap(..., MAP_FIXED, -1, 0)`, so a later
//! commit faults in zero-filled pages. `madvise(MADV_FREE)` was evaluated, but on
//! Apple Silicon macOS it is a lazy reclaim hint: after `mprotect(PROT_NONE)` +
//! `MADV_FREE` and a later re-commit, previously written contents can remain
//! observable. Replacing the subrange also resets its backing and protection
//! state without disturbing neighboring mappings or the reservation's base/size.

use std::ffi::{CString, c_void};
use std::sync::atomic::{AtomicU64, Ordering};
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

pub use crate::unix_ipc::{UnixIpcStream, UnixLocalIpcListener, connect_unix_local_ipc};

static NEXT_SHM_ID: AtomicU64 = AtomicU64::new(1);

/// macOS `shm_open` + immediate `shm_unlink` anonymous shared memory section.
#[derive(Debug)]
pub(crate) struct DarwinPhysicalSection {
    fd: libc::c_int,
    view: *mut u8,
    size: usize,
}

// SAFETY: The POSIX shm file descriptor and MAP_SHARED linear view are process-wide and
// safe to share across threads; callers synchronize conflicting byte accesses.
unsafe impl Send for DarwinPhysicalSection {}
unsafe impl Sync for DarwinPhysicalSection {}

impl DarwinPhysicalSection {
    pub(crate) fn allocate(size: usize) -> OsResult<Self> {
        let len_off = libc::off_t::try_from(size)
            .map_err(|_| OsError::InvalidArgument("physical section size overflows off_t"))?;
        let pid = std::process::id();
        let mut fd = -1;
        for _ in 0..16 {
            let seq = NEXT_SHM_ID.fetch_add(1, Ordering::Relaxed);
            // Keep name strictly under Darwin's 31-byte `PSHMNAMLEN` limit (including NUL).
            let name = format!("/nxp-{pid:x}-{seq:x}");
            let c_name = CString::new(name)
                .map_err(|_| OsError::InvalidArgument("invalid shm object name"))?;
            // SAFETY: creating a unique private POSIX shared memory object.
            let candidate = unsafe {
                libc::shm_open(
                    c_name.as_ptr(),
                    libc::O_RDWR | libc::O_CREAT | libc::O_EXCL,
                    0o600,
                )
            };
            if candidate >= 0 {
                // Immediately unlink so the object cannot leak a name on crash.
                // SAFETY: `c_name` is the object we just created above.
                unsafe { libc::shm_unlink(c_name.as_ptr()) };
                fd = candidate;
                break;
            }
            let err = std::io::Error::last_os_error();
            if err.raw_os_error() != Some(libc::EEXIST) {
                return Err(OsError::Io(err));
            }
        }
        if fd < 0 {
            return Err(OsError::OutOfMemory);
        }
        // SAFETY: sizing our freshly created shm fd to `size` bytes.
        if unsafe { libc::ftruncate(fd, len_off) } != 0 {
            let err = std::io::Error::last_os_error();
            // SAFETY: closing the fd we just opened before returning the error.
            unsafe { libc::close(fd) };
            return Err(OsError::Io(err));
        }
        // SAFETY: mapping the entire shm object as a shared read/write host linear view.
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

impl Drop for DarwinPhysicalSection {
    fn drop(&mut self) {
        if !self.view.is_null() && self.size > 0 {
            // SAFETY: `self.view` was returned by `mmap(..., self.size, ...)` in `allocate`.
            unsafe { libc::munmap(self.view.cast::<c_void>(), self.size) };
        }
        if self.fd >= 0 {
            // SAFETY: `self.fd` was returned by `shm_open` in `allocate`.
            unsafe { libc::close(self.fd) };
        }
    }
}

fn query_page_size() -> usize {
    // SAFETY: `sysconf(_SC_PAGESIZE)` takes no pointers and is always safe to call.
    let ps = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if ps <= 0 {
        return 4096;
    }
    let ps = ps as usize;
    if ps < 4096 || !ps.is_power_of_two() {
        return 4096;
    }
    ps
}

fn validate_darwin_reserve(size: usize, alignment: usize, page_size: usize) -> OsResult<usize> {
    let align = validate_reserve_args(size, alignment)?;
    if !size.is_multiple_of(page_size) || !align.is_multiple_of(page_size) {
        return Err(OsError::InvalidArgument(
            "reserve size and alignment must be multiples of the host page size",
        ));
    }
    Ok(align)
}

fn to_darwin_prot(prot: MemoryProtection) -> i32 {
    match prot {
        MemoryProtection::NoAccess => libc::PROT_NONE,
        MemoryProtection::ReadOnly => libc::PROT_READ,
        MemoryProtection::ReadWrite => libc::PROT_READ | libc::PROT_WRITE,
        MemoryProtection::Execute => libc::PROT_EXEC,
        MemoryProtection::ExecuteRead => libc::PROT_READ | libc::PROT_EXEC,
        MemoryProtection::ExecuteReadWrite => libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
    }
}

fn is_executable_prot(prot: MemoryProtection) -> bool {
    matches!(
        prot,
        MemoryProtection::Execute
            | MemoryProtection::ExecuteRead
            | MemoryProtection::ExecuteReadWrite
    )
}

fn map_mprotect_error(prot: MemoryProtection, err: std::io::Error) -> OsError {
    let raw = err.raw_os_error().unwrap_or(0);
    if is_executable_prot(prot)
        && (raw == libc::EACCES || raw == libc::EPERM || raw == libc::ENOTSUP)
    {
        return OsError::Unsupported(
            "executable memory protection denied by macOS code-signing/W^X policy",
        );
    }
    if raw == libc::ENOMEM {
        return OsError::InvalidAddress;
    }
    OsError::Io(err)
}

/// Compute the aligned base and leading/trailing slack of a fresh `mmap` range.
///
/// Returns `None` if the address arithmetic would overflow or the base would be null.
fn trim_layout(
    raw_addr: usize,
    size: usize,
    align: usize,
    total: usize,
) -> Option<(usize, usize, usize, usize)> {
    if raw_addr == 0 {
        return None;
    }
    let aligned = raw_addr.checked_add(align - 1)? & !(align - 1);
    let prefix = aligned.checked_sub(raw_addr)?;
    let suffix_addr = aligned.checked_add(size)?;
    let raw_end = raw_addr.checked_add(total)?;
    let suffix = raw_end.checked_sub(suffix_addr)?;
    Some((aligned, prefix, suffix_addr, suffix))
}

/// macOS `mmap` / `mprotect` / `munmap` (plus `MAP_FIXED` decommit) [`HostMemory`] backend.
///
/// `page_size` is queried from `sysconf(_SC_PAGESIZE)` (16 KiB on Apple Silicon,
/// 4 KiB on other configurations). All subrange validation uses the host page size;
/// see the module documentation for the 4 KiB guest versus 16 KiB host contract and
/// the executable-memory W^X policy mapping.
#[derive(Debug)]
pub struct DarwinMemory {
    page_size: usize,
}

impl DarwinMemory {
    /// Create a [`DarwinMemory`] instance querying `_SC_PAGESIZE`.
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
        let align = validate_darwin_reserve(size, alignment, self.page_size)?;
        let total = size
            .checked_add(align)
            .ok_or(OsError::InvalidArgument("size + alignment overflow"))?;

        // SAFETY: anonymous private `PROT_NONE` reservation of `total` bytes.
        let raw = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                total,
                libc::PROT_NONE,
                libc::MAP_PRIVATE | libc::MAP_ANON,
                -1,
                0,
            )
        };
        if raw == libc::MAP_FAILED {
            let err = std::io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::ENOMEM) {
                return Err(OsError::OutOfMemory);
            }
            return Err(OsError::Io(err));
        }

        let raw_addr = raw as usize;
        let Some((aligned, prefix, suffix_addr, suffix)) =
            trim_layout(raw_addr, size, align, total)
        else {
            // SAFETY: `raw` is the fresh mapping of `total` bytes returned by `mmap`;
            // alignment arithmetic overflow makes the mapping unusable.
            unsafe { libc::munmap(raw, total) };
            return Err(OsError::InvalidAddress);
        };

        if prefix > 0 {
            // SAFETY: `raw..raw+prefix` is the unused unaligned leading part of our
            // own fresh mapping.
            let rc = unsafe { libc::munmap(raw, prefix) };
            if rc != 0 {
                let err = std::io::Error::last_os_error();
                // SAFETY: prefix trimming failed, so the full fresh mapping
                // `raw..raw+total` is still owned by us; release it best-effort so
                // the caller is not charged for an unreturnable region.
                unsafe { libc::munmap(raw, total) };
                return Err(OsError::Io(err));
            }
        }
        if suffix > 0 {
            // SAFETY: `suffix_addr..suffix_addr+suffix` is the unused trailing part of
            // our own fresh mapping.
            let rc = unsafe { libc::munmap(suffix_addr as *mut c_void, suffix) };
            if rc != 0 {
                let err = std::io::Error::last_os_error();
                // SAFETY: the prefix was already unmapped (or was zero), so
                // `aligned..raw+total` is the remaining fresh mapping owned by us
                // (`total - prefix` bytes); release it best-effort before returning
                // the trim error.
                let remaining_len = total - prefix;
                unsafe { libc::munmap(aligned as *mut c_void, remaining_len) };
                return Err(OsError::Io(err));
            }
        }

        Ok(VirtualRegion::from_raw(aligned, size, write_watch))
    }
}

impl Default for DarwinMemory {
    fn default() -> Self {
        Self::new()
    }
}

impl HostMemory for DarwinMemory {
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
        let align = validate_darwin_reserve(size, alignment, self.page_size)?;
        if let Some(hint) = preferred_base
            && hint != 0
            && hint.is_multiple_of(align)
        {
            // SAFETY: hint-only anonymous `PROT_NONE` mmap without `MAP_FIXED`; macOS
            // treats the address as advisory and never overwrites existing mappings.
            let raw = unsafe {
                libc::mmap(
                    hint as *mut c_void,
                    size,
                    libc::PROT_NONE,
                    libc::MAP_PRIVATE | libc::MAP_ANON,
                    -1,
                    0,
                )
            };
            if raw != libc::MAP_FAILED {
                let addr = raw as usize;
                if addr != 0 && addr.is_multiple_of(align) {
                    return Ok(VirtualRegion::from_raw(addr, size, false));
                }
                // SAFETY: `raw` is a fresh anonymous mapping of `size` bytes that did
                // not satisfy `align`.
                unsafe { libc::munmap(raw, size) };
            }
        }
        self.reserve(size, alignment)
    }

    fn reserve_watched(&self, size: usize, alignment: usize) -> OsResult<VirtualRegion> {
        // DarwinPageWatch is unsupported, so claiming write-watch state would be fake.
        self.reserve_internal(size, alignment, false)
    }

    fn commit(
        &self,
        region: &VirtualRegion,
        offset: usize,
        size: usize,
        prot: MemoryProtection,
    ) -> OsResult<()> {
        if region.base() == 0 || region.size() == 0 {
            return Err(OsError::InvalidAddress);
        }
        let addr = validate_subrange(region, offset, size, self.page_size)?;
        // SAFETY: `addr..addr+size` lies strictly inside the live reservation owned by
        // `region`, and `size` is a non-zero host-page multiple.
        let rc = unsafe { libc::mprotect(addr as *mut c_void, size, to_darwin_prot(prot)) };
        if rc != 0 {
            return Err(map_mprotect_error(prot, std::io::Error::last_os_error()));
        }
        Ok(())
    }

    /// Decommit replaces the validated subrange with a fresh anonymous
    /// `PROT_NONE` mapping via `mmap(addr, size, PROT_NONE, MAP_PRIVATE | MAP_ANON
    /// | MAP_FIXED, -1, 0)`.
    ///
    /// `MADV_FREE` was evaluated first, but on Apple Silicon macOS it is a lazy
    /// reclaim hint: after `mprotect(PROT_NONE)` + `madvise(MADV_FREE)` and a
    /// later re-commit, previously written contents can remain observable.
    /// Replacing the subrange with a fresh anonymous mapping gives deterministic
    /// zero-filled pages on the next commit and drops this process's mapping of
    /// the old backing pages (they are freed once no other mappings reference
    /// them). Neighboring mappings and the reservation's base and size are
    /// unchanged. `MAP_FIXED` is used only after `validate_subrange` proves
    /// `[addr, addr + size)` lies entirely inside `region` on host-page
    /// boundaries, so nothing outside the validated subrange is touched. The
    /// replaced range is left `PROT_NONE`, so later `commit`/`protect` calls
    /// (including executable protections and their W^X error mapping) behave
    /// like a freshly reserved range. If `mmap` fails, the error is returned and
    /// no partial decommit is reported.
    fn decommit(&self, region: &VirtualRegion, offset: usize, size: usize) -> OsResult<()> {
        if region.base() == 0 || region.size() == 0 {
            return Err(OsError::InvalidAddress);
        }
        let addr = validate_subrange(region, offset, size, self.page_size)?;
        // SAFETY: `addr..addr+size` is a validated host-page-aligned subrange
        // strictly inside the live reservation owned by `region`. `MAP_FIXED`
        // atomically replaces exactly those pages with a fresh private anonymous
        // `PROT_NONE` mapping; nothing outside `addr..addr+size` is affected.
        let raw = unsafe {
            libc::mmap(
                addr as *mut c_void,
                size,
                libc::PROT_NONE,
                libc::MAP_PRIVATE | libc::MAP_ANON | libc::MAP_FIXED,
                -1,
                0,
            )
        };
        if raw == libc::MAP_FAILED {
            return Err(OsError::Io(std::io::Error::last_os_error()));
        }
        if raw as usize != addr {
            // Defensive: MAP_FIXED must return the requested address; release any
            // unexpected fresh mapping and report failure rather than fake success.
            // SAFETY: `raw` is a fresh mapping of `size` bytes returned by `mmap`.
            unsafe { libc::munmap(raw, size) };
            return Err(OsError::Io(std::io::Error::other(
                "MAP_FIXED mmap returned an unexpected address",
            )));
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
        if region.base() == 0 || region.size() == 0 {
            return Err(OsError::InvalidAddress);
        }
        let addr = validate_subrange(region, offset, size, self.page_size)?;
        // SAFETY: `addr..addr+size` lies strictly inside the live reservation owned by
        // `region`, and `size` is a non-zero host-page multiple.
        let rc = unsafe { libc::mprotect(addr as *mut c_void, size, to_darwin_prot(prot)) };
        if rc != 0 {
            return Err(map_mprotect_error(prot, std::io::Error::last_os_error()));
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
                libc::MAP_PRIVATE | libc::MAP_ANON | libc::MAP_FIXED,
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

const PAGE_WATCH_UNSUPPORTED: &str = "macOS dirty-page watch is not implemented on Mach VM";

/// macOS [`PageWatch`] stub returning [`OsError::Unsupported`].
///
/// ## macOS Design Notes
///
/// Mach VM exposes no public user-space dirty-page watch equivalent to Windows
/// `MEM_WRITE_WATCH` / `GetWriteWatch` or Linux `userfaultfd` write-protect faults:
///
/// - `mincore` can report `MINCORE_MODIFIED` / `MINCORE_REFERENCED` snapshots per
///   host page (16 KiB granularity on Apple Silicon), but it is a residency and
///   modified query with no atomic per-range dirty-bit reset and no callback, so it
///   cannot provide [`PageWatch`] poll/reset semantics reliably.
/// - A trap-based mechanism (future dedicated slice) would write-protect pages
///   read-only (`mprotect(PROT_READ)`) and catch write faults via an in-process
///   `SIGSEGV` `SA_SIGINFO` handler or a Mach exception port, record the faulting
///   host-page address, restore write access, and re-arm on reset. Risks include
///   async-signal-safety, coexistence with language runtimes and hardened-runtime/JIT
///   restrictions, and 16 KiB host granularity versus 4 KiB guest pages.
/// - Mach `VM_PROT_TRACE` and region-info calls are not a user-space dirty-page
///   watch.
///
/// This stub refuses explicitly with no state, hashing, or fake handles.
/// `DarwinMemory::reserve_watched` therefore returns a plain reservation with
/// `write_watch == false`.
#[derive(Debug, Default)]
pub struct DarwinPageWatch;

impl DarwinPageWatch {
    /// Construct a [`DarwinPageWatch`] stub.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl PageWatch for DarwinPageWatch {
    fn register_watch(
        &self,
        _region: &VirtualRegion,
        _callback: Option<WatchCallback>,
    ) -> OsResult<WatchHandle> {
        Err(OsError::Unsupported(PAGE_WATCH_UNSUPPORTED))
    }

    fn poll_dirty_pages(&self, _handle: &WatchHandle, _reset: bool) -> OsResult<Vec<usize>> {
        Err(OsError::Unsupported(PAGE_WATCH_UNSUPPORTED))
    }

    fn reset_dirty_pages(&self, _handle: &WatchHandle) -> OsResult<()> {
        Err(OsError::Unsupported(PAGE_WATCH_UNSUPPORTED))
    }

    fn unregister_watch(&self, _handle: WatchHandle) -> OsResult<()> {
        Err(OsError::Unsupported(PAGE_WATCH_UNSUPPORTED))
    }
}

/// `mach_timebase_info_data_t` from Darwin `<mach/mach_time.h>`.
///
/// Declared locally because `libc` marks its equivalent struct and functions
/// deprecated in favor of the external `mach2` crate; Nyxia keeps the existing
/// `libc` dependency and links these symbols from Darwin's libSystem.
#[repr(C)]
struct MachTimebaseInfo {
    numer: u32,
    denom: u32,
}

// SAFETY: both functions are C ABI symbols provided by Darwin libSystem, which is
// linked by default on macOS targets. `mach_timebase_info` writes two `u32`
// fields through a valid pointer; `mach_absolute_time` takes no arguments.
unsafe extern "C" {
    fn mach_absolute_time() -> u64;
    fn mach_timebase_info(info: *mut MachTimebaseInfo) -> i32;
}

/// macOS Mach monotonic clock [`HostClock`] backend.
///
/// `now_ticks` returns `mach_absolute_time()` ticks and `frequency_hz` derives the
/// tick rate from `mach_timebase_info` (`ticks * numer / denom` nanoseconds).
/// `now_nanos` uses that exact rational conversion directly rather than the default
/// integer-Hz calculation. If `mach_timebase_info` fails or reports a zero numerator
/// or denominator, the clock falls back defensively to `1/1` and a frequency of
/// 1 GHz without panicking.
#[derive(Debug, Clone, Copy)]
pub struct DarwinClock {
    numer: u32,
    denom: u32,
    frequency_hz: u64,
}

impl DarwinClock {
    /// Create a [`DarwinClock`] instance querying `mach_timebase_info`.
    #[must_use]
    pub fn new() -> Self {
        let mut info = MachTimebaseInfo { numer: 0, denom: 0 };
        // SAFETY: `info` is valid writable stack storage for `mach_timebase_info`.
        let rc = unsafe { mach_timebase_info(&mut info) };
        let (numer, denom) = if rc == 0 && info.numer > 0 && info.denom > 0 {
            (info.numer, info.denom)
        } else {
            (1, 1)
        };
        let scaled = 1_000_000_000u128 * u128::from(denom);
        let rounded = (scaled + u128::from(numer) / 2) / u128::from(numer);
        let frequency_hz = rounded.clamp(1, u128::from(u64::MAX)) as u64;
        Self {
            numer,
            denom,
            frequency_hz,
        }
    }
}

impl Default for DarwinClock {
    fn default() -> Self {
        Self::new()
    }
}

impl HostClock for DarwinClock {
    fn now_ticks(&self) -> u64 {
        // SAFETY: `mach_absolute_time` takes no arguments and cannot fail.
        unsafe { mach_absolute_time() }
    }

    fn frequency_hz(&self) -> u64 {
        self.frequency_hz
    }

    fn now_nanos(&self) -> u64 {
        let ticks = self.now_ticks();
        let nanos = (u128::from(ticks) * u128::from(self.numer)) / u128::from(self.denom);
        nanos.min(u128::from(u64::MAX)) as u64
    }

    fn sleep(&self, duration: Duration) {
        std::thread::sleep(duration);
    }
}

/// macOS fallback implementation of [`SignedLibraryLoader`].
///
/// AMD FidelityFX SDK 2.4 does not ship macOS runtime libraries, so this loader
/// validates path containment and returns
/// [`LibraryLoadError::UnsupportedPlatform`] for files inside the folder.
#[derive(Debug, Default, Clone, Copy)]
pub struct DarwinSignedLibraryLoader;

impl DarwinSignedLibraryLoader {
    /// Create a new macOS signed-library loader fallback.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl SignedLibraryLoader for DarwinSignedLibraryLoader {
    fn unsupported_platform(&self) -> Option<&'static str> {
        UnsupportedSignedLibraryLoader::new("macOS").unsupported_platform()
    }

    fn verify_in_dir(
        &self,
        allowed_dir: &std::path::Path,
        library_path: &std::path::Path,
        expected_signers: &[&str],
    ) -> Result<std::path::PathBuf, LibraryLoadError> {
        UnsupportedSignedLibraryLoader::new("macOS").verify_in_dir(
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
        UnsupportedSignedLibraryLoader::new("macOS").load_verified_in_dir(
            allowed_dir,
            library_path,
            expected_signers,
        )
    }
}

#[cfg(test)]
mod tests {
    use crate::error::OsError;
    use crate::memory::{ALLOCATION_GRANULARITY, VirtualRegion};
    use crate::watch::{PageWatch, WatchHandle};

    use super::DarwinPageWatch;

    #[test]
    fn page_watch_stub_returns_unsupported_for_every_method() {
        let watch = DarwinPageWatch::new();
        let region = VirtualRegion::from_raw(0x10000, ALLOCATION_GRANULARITY, false);
        assert!(matches!(
            watch.register_watch(&region, None),
            Err(OsError::Unsupported(_))
        ));
        let handle = WatchHandle {
            id: 1,
            base: 0x10000,
            size: ALLOCATION_GRANULARITY,
        };
        assert!(matches!(
            watch.poll_dirty_pages(&handle, true),
            Err(OsError::Unsupported(_))
        ));
        assert!(matches!(
            watch.poll_dirty_pages(&handle, false),
            Err(OsError::Unsupported(_))
        ));
        assert!(matches!(
            watch.poll_dirty_pages_in_range(&handle, 0, ALLOCATION_GRANULARITY, true),
            Err(OsError::Unsupported(_))
        ));
        assert!(matches!(
            watch.reset_dirty_pages(&handle),
            Err(OsError::Unsupported(_))
        ));
        assert!(matches!(
            watch.unregister_watch(handle),
            Err(OsError::Unsupported(_))
        ));
    }
}
