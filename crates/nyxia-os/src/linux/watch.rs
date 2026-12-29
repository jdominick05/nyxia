//! Linux [`PageWatch`] backend over `userfaultfd` (`UFFD_FEATURE_WP_ASYNC`) and
//! `/proc/self/pagemap` `PAGEMAP_SCAN` (`PM_SCAN_WP_MATCHING | PM_SCAN_CHECK_WPASYNC`).
//!
//! # Kernel requirements
//!
//! Requires **Linux kernel `>= 6.7`** built with `CONFIG_USERFAULTFD=y`, architecture
//! `HAVE_ARCH_USERFAULTFD_WP` support (present on `x86_64`, `aarch64`, and others), and
//! `/proc/self/pagemap` `PAGEMAP_SCAN` ioctl support:
//!
//! - `UFFD_USER_MODE_ONLY` (Linux 5.11+) allows unprivileged processes to open a
//!   `userfaultfd` even under the default `vm.unprivileged_userfaultfd = 0` sysctl.
//! - `UFFD_FEATURE_WP_UNPOPULATED` (Linux 6.4+) and `UFFD_FEATURE_WP_ASYNC` (Linux 6.7+)
//!   enable kernel-resolved asynchronous write-protection without a user-space fault thread.
//! - `PAGEMAP_SCAN` with `PM_SCAN_WP_MATCHING | PM_SCAN_CHECK_WPASYNC` (Linux 6.7+)
//!   atomically reads `PAGE_IS_WRITTEN` and re-arms write protection in a single ioctl.
//!
//! Every missing piece (old kernel, restricted `vm.unprivileged_userfaultfd`, container
//! seccomp filtering, missing `UFFD_USER_MODE_ONLY`, missing `PAGEMAP_SCAN` or `/proc`,
//! or an unsupported VMA / page / huge-page type) fails at [`PageWatch::register_watch`]
//! with [`OsError::Unsupported`] so callers fall back to hashing.
//!
//! # Edge-case and concurrency semantics
//!
//! - **Remapped memory (`mmap(MAP_FIXED)` / `mremap`):** Replacing part of a watched
//!   region installs a VMA without `VM_UFFD_WP` (or removes the VMA from its original VA).
//!   `PAGEMAP_SCAN` with `PM_SCAN_CHECK_WPASYNC` aborts the scan upon encountering any VMA
//!   that lacks asynchronous WP tracking (`EPERM` / `EINVAL`). On any scan failure or
//!   incomplete walk (`walk_end < end`), `poll_dirty_pages` and `poll_dirty_pages_in_range`
//!   conservatively report every page in the requested range as written so no write is ever
//!   lost silently. `LinuxWatchEntry::drop` only unregisters VMAs bound to its own `uffd`
//!   context (`userfaultfd_unregister` checks `vma->vm_userfaultfd_ctx == ctx`), so an
//!   unrelated mapping now occupying that address is never disturbed.
//! - **Decommitted memory (`mprotect(PROT_NONE)` + `madvise(MADV_DONTNEED)`):**
//!   `mprotect` preserves `VM_UFFD_WP` and `vm_userfaultfd_ctx` across VMA splits, so
//!   `PM_SCAN_CHECK_WPASYNC` continues to succeed across mixed committed/uncommitted ranges.
//!   `MADV_DONTNEED` discards physical backing pages (leaving `pte_none` / clean markers);
//!   subsequent re-commit + write faults in a fresh private page with `pte_uffd_wp == 0`,
//!   which is reported as `PAGE_IS_WRITTEN`. Pure reads of untouched pages map the shared
//!   read-only zero page (`PAGE_IS_PFNZERO`), excluded via `category_inverted = PAGE_IS_PFNZERO`
//!   so reads do not cause false positives while any write CoWs to a private non-zero PFN.
//! - **Unmapped memory (`munmap` / `HostMemory::free` before `unregister_watch`):**
//!   `munmap` detaches VMAs from `uffd` in the kernel (`userfaultfd_unmap_complete`).
//!   `LinuxPageWatch` never dereferences region memory through raw pointers—it passes only
//!   virtual address integers to kernel ioctls—so scanning or unregistering an unmapped
//!   region cannot cause memory unsafety or faults. If the range was reused by another
//!   mapping, `PM_SCAN_CHECK_WPASYNC` aborts and triggers the full-range conservative report.
//! - **Kernel writes into watched memory (`read()`, `pread()`, `recv()`, `copy_to_user()`):**
//!   We negotiate `UFFD_FEATURE_WP_ASYNC | UFFD_FEATURE_WP_UNPOPULATED` and register only
//!   `UFFDIO_REGISTER_MODE_WP` (never `MODE_MISSING` or `MODE_MINOR`). When the kernel
//!   writes to a write-protected or unpopulated page via `copy_to_user()` / GUP `FOLL_WRITE`,
//!   `do_wp_page()` and `pte_marker_handle_uffd_wp()` check `userfaultfd_wp_async(vma)`
//!   before `handle_userfault()`, clearing `uffd-wp` inline without calling
//!   `handle_userfault()`. Therefore `UFFD_USER_MODE_ONLY` never triggers `SIGBUS` or
//!   `EFAULT` on kernel `read()`, and the next `PAGEMAP_SCAN` observes `PAGE_IS_WRITTEN`.
//! - **Concurrent writes by another thread during a scan:**
//!   Under `PAGEMAP_SCAN` with `PM_SCAN_WP_MATCHING`, the kernel holds the per-page-table
//!   lock while reading each PTE and installing `uffd-wp`, and flushes TLBs before the
//!   ioctl returns. A concurrent store that completes before the page's PTE is scanned is
//!   reported by this scan; a store after the PTE is write-protected faults through
//!   `do_wp_page()` (serialized on the page-table lock) and clears `uffd-wp`, guaranteeing
//!   it is observed by the next scan. Across multi-batch ioctl loops, pages already covered
//!   in an earlier batch are already write-protected and TLB-flushed, so concurrent writes
//!   to them fault and stay dirty for the next scan. Each watch entry also holds a
//!   per-entry `op_lock` so concurrent polls on the same handle never interleave batches,
//!   and `WatchCallback` is invoked only after all locks are released.

use std::collections::HashMap;
use std::mem::size_of;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use crate::error::{OsError, OsResult};
use crate::memory::VirtualRegion;
use crate::watch::{PageWatch, WatchCallback, WatchHandle, validate_watch_subrange};

use super::memory::query_page_size;
use super::uapi::{
    PAGE_IS_PFNZERO, PAGE_IS_WRITTEN, PAGEMAP_SCAN, PM_SCAN_CHECK_WPASYNC, PM_SCAN_WP_MATCHING,
    PageRegion, PmScanArg, UFFD_API, UFFD_API_REQUIRED_IOCTLS, UFFD_FEATURE_WP_ASYNC,
    UFFD_FEATURE_WP_UNPOPULATED, UFFD_USER_MODE_ONLY, UFFDIO_API, UFFDIO_REGISTER,
    UFFDIO_REGISTER_MODE_WP, UFFDIO_UNREGISTER, UffdioApi, UffdioRange, UffdioRegister,
};

const REQUIRED_UFFD_FEATURES: u64 = UFFD_FEATURE_WP_ASYNC | UFFD_FEATURE_WP_UNPOPULATED;

struct LinuxWatchEntry {
    base: usize,
    size: usize,
    /// Per-watch `userfaultfd` descriptor (belongs to the watch entry, not the reservation).
    uffd: OwnedFd,
    /// Shared `/proc/self/pagemap` descriptor kept alive for the lifetime of this entry.
    pagemap: Arc<OwnedFd>,
    callback: Option<WatchCallback>,
    /// Serializes multi-batch scans and resets on this handle without blocking writer threads.
    op_lock: Mutex<()>,
}

impl Drop for LinuxWatchEntry {
    fn drop(&mut self) {
        let range = UffdioRange {
            start: self.base as u64,
            len: self.size as u64,
        };
        // SAFETY: `self.uffd` is a live userfaultfd owned exclusively by this entry.
        // `UFFDIO_UNREGISTER` only detaches VMAs bound to this `uffd` context; if the region
        // was already unmapped or remapped, unrelated mappings are left untouched. Dropping
        // `self.uffd` (`OwnedFd`) immediately afterwards closes the descriptor and detaches
        // any remaining VMAs via kernel `userfaultfd_release`.
        let _ = unsafe {
            libc::ioctl(
                self.uffd.as_raw_fd(),
                UFFDIO_UNREGISTER,
                &range as *const UffdioRange,
            )
        };
    }
}

/// Linux `userfaultfd` (`UFFD_FEATURE_WP_ASYNC`) + `PAGEMAP_SCAN` [`PageWatch`] backend.
///
/// Requires Linux kernel `>= 6.7` (see module documentation). Returns
/// [`OsError::Unsupported`] at registration when any required kernel feature, permission,
/// or mapping capability is missing so callers fall back to hashing.
pub struct LinuxPageWatch {
    page_size: usize,
    next_id: AtomicU64,
    // Field drop order matters: drop `entries` (unregistering and closing every per-watch
    // `uffd`) before releasing the final cached `/proc/self/pagemap` descriptor.
    entries: Mutex<HashMap<u64, Arc<LinuxWatchEntry>>>,
    pagemap: Mutex<Option<Arc<OwnedFd>>>,
    #[cfg(test)]
    injected_open_errno: Option<libc::c_int>,
}

const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<LinuxPageWatch>();
};

impl std::fmt::Debug for LinuxPageWatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LinuxPageWatch")
            .field("page_size", &self.page_size)
            .finish()
    }
}

impl LinuxPageWatch {
    /// Construct a [`LinuxPageWatch`] tracker querying the host page size (`_SC_PAGESIZE`).
    #[must_use]
    pub fn new() -> Self {
        Self {
            page_size: query_page_size(),
            next_id: AtomicU64::new(1),
            entries: Mutex::new(HashMap::new()),
            pagemap: Mutex::new(None),
            #[cfg(test)]
            injected_open_errno: None,
        }
    }

    #[cfg(test)]
    pub(super) fn with_injected_open_errno(errno: libc::c_int) -> Self {
        Self {
            page_size: query_page_size(),
            next_id: AtomicU64::new(1),
            entries: Mutex::new(HashMap::new()),
            pagemap: Mutex::new(None),
            injected_open_errno: Some(errno),
        }
    }

    #[cfg(test)]
    pub(super) fn entry_count(&self) -> usize {
        self.entries.lock().unwrap_or_else(|e| e.into_inner()).len()
    }

    #[cfg(test)]
    pub(super) fn entry_uffd_raw_fd(&self, handle: &WatchHandle) -> Option<libc::c_int> {
        let guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        guard.get(&handle.id).map(|e| e.uffd.as_raw_fd())
    }

    #[cfg(test)]
    pub(super) fn pagemap_raw_fd(&self) -> Option<libc::c_int> {
        let guard = self.pagemap.lock().unwrap_or_else(|e| e.into_inner());
        guard.as_ref().map(|fd| fd.as_raw_fd())
    }

    fn open_userfaultfd(&self) -> OsResult<OwnedFd> {
        #[cfg(test)]
        if let Some(errno) = self.injected_open_errno {
            return Err(classify_uffd_open_error(std::io::Error::from_raw_os_error(
                errno,
            )));
        }

        let flags: libc::c_long =
            (libc::O_CLOEXEC | libc::O_NONBLOCK | UFFD_USER_MODE_ONLY) as libc::c_long;
        // SAFETY: `SYS_userfaultfd` takes one integer flags argument and returns either a
        // fresh file descriptor (`>= 0`) or `-1` with `errno` set.
        let ret = unsafe { libc::syscall(libc::SYS_userfaultfd, flags) };
        if ret < 0 {
            return Err(classify_uffd_open_error(std::io::Error::last_os_error()));
        }
        let Ok(fd) = libc::c_int::try_from(ret) else {
            return Err(OsError::Io(std::io::Error::other(
                "userfaultfd syscall returned out-of-range file descriptor",
            )));
        };
        // SAFETY: `fd >= 0` was freshly returned by `SYS_userfaultfd` and is uniquely owned here.
        Ok(unsafe { OwnedFd::from_raw_fd(fd) })
    }

    fn get_or_open_pagemap_candidate(&self) -> OsResult<(Arc<OwnedFd>, bool)> {
        {
            let guard = self.pagemap.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(fd) = guard.as_ref() {
                return Ok((Arc::clone(fd), false));
            }
        }
        let fd = open_pagemap()?;
        Ok((Arc::new(fd), true))
    }

    fn cache_pagemap(&self, pagemap: &Arc<OwnedFd>) {
        let mut guard = self.pagemap.lock().unwrap_or_else(|e| e.into_inner());
        if guard.is_none() {
            *guard = Some(Arc::clone(pagemap));
        }
    }

    fn lookup_entry(&self, handle: &WatchHandle) -> OsResult<Arc<LinuxWatchEntry>> {
        let guard = self.entries.lock().map_err(|_| OsError::InvalidAddress)?;
        guard
            .get(&handle.id)
            .cloned()
            .ok_or(OsError::InvalidAddress)
    }

    fn poll_entry_range(
        &self,
        entry: &LinuxWatchEntry,
        range_start: usize,
        range_size: usize,
        reset: bool,
    ) -> Vec<usize> {
        let dirty = {
            let _op_guard = entry.op_lock.lock().unwrap_or_else(|e| e.into_inner());
            let outcome = scan_pagemap_range(
                entry.pagemap.as_raw_fd(),
                range_start,
                range_size,
                self.page_size,
                reset,
                true,
            );
            finish_scan_or_fallback_all_pages(outcome, range_start, range_size, self.page_size)
        };

        if let Some(cb) = entry.callback.as_ref() {
            for &addr in &dirty {
                cb(addr);
            }
        }
        dirty
    }
}

impl Default for LinuxPageWatch {
    fn default() -> Self {
        Self::new()
    }
}

impl PageWatch for LinuxPageWatch {
    fn register_watch(
        &self,
        region: &VirtualRegion,
        callback: Option<WatchCallback>,
    ) -> OsResult<WatchHandle> {
        if !region.is_write_watched() {
            return Err(OsError::InvalidArgument(
                "VirtualRegion was not reserved with reserve_watched",
            ));
        }
        let base = region.base();
        let size = region.size();
        if base == 0 || size == 0 || base.checked_add(size).is_none() {
            return Err(OsError::InvalidAddress);
        }
        if !base.is_multiple_of(self.page_size) || !size.is_multiple_of(self.page_size) {
            return Err(OsError::InvalidArgument(
                "watched region base and size must be multiples of the host page size",
            ));
        }

        // 1. Open a per-watch userfaultfd restricted to user-mode faults.
        let uffd = self.open_userfaultfd()?;
        // 2. Negotiate UFFD_FEATURE_WP_ASYNC | UFFD_FEATURE_WP_UNPOPULATED (Linux >= 6.7).
        negotiate_uffd_api(&uffd)?;
        // 3. Register `[base, base + size)` for write-protection only (never MODE_MISSING).
        register_uffd_range(&uffd, base, size)?;

        // 4. Open (or reuse) `/proc/self/pagemap`, deferring caching until the probe passes
        //    so a refused registration leaves zero file descriptors open.
        let (pagemap, newly_opened) = self.get_or_open_pagemap_candidate()?;

        // Wrap `uffd` in `LinuxWatchEntry` before probing `PAGEMAP_SCAN` so any probe
        // failure automatically runs `UFFDIO_UNREGISTER` and closes `uffd` on drop.
        let entry = Arc::new(LinuxWatchEntry {
            base,
            size,
            uffd,
            pagemap: Arc::clone(&pagemap),
            callback,
            op_lock: Mutex::new(()),
        });

        // 5. Probe `PAGEMAP_SCAN` with `PM_SCAN_WP_MATCHING | PM_SCAN_CHECK_WPASYNC` across
        //    the entire region: verifies kernel support, confirms every VMA in the region has
        //    async WP enabled, and arms write-protection on any already-populated pages.
        match scan_pagemap_range(
            entry.pagemap.as_raw_fd(),
            base,
            size,
            self.page_size,
            true,
            false,
        ) {
            ScanOutcome::Complete(_) => {}
            ScanOutcome::Error(err) => return Err(classify_pagemap_scan_probe_error(err)),
            ScanOutcome::Incomplete => {
                return Err(OsError::Unsupported(
                    "PAGEMAP_SCAN did not cover the entire watched range",
                ));
            }
        }

        if newly_opened {
            self.cache_pagemap(&pagemap);
        }

        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let mut guard = self.entries.lock().map_err(|_| OsError::InvalidAddress)?;
        guard.insert(id, entry);
        Ok(WatchHandle { id, base, size })
    }

    fn poll_dirty_pages(&self, handle: &WatchHandle, reset: bool) -> OsResult<Vec<usize>> {
        let entry = self.lookup_entry(handle)?;
        Ok(self.poll_entry_range(&entry, entry.base, entry.size, reset))
    }

    fn poll_dirty_pages_in_range(
        &self,
        handle: &WatchHandle,
        offset: usize,
        size: usize,
        reset: bool,
    ) -> OsResult<Vec<usize>> {
        let entry = self.lookup_entry(handle)?;
        let range_start =
            validate_watch_subrange(entry.base, entry.size, offset, size, self.page_size)?;
        Ok(self.poll_entry_range(&entry, range_start, size, reset))
    }

    fn reset_dirty_pages(&self, handle: &WatchHandle) -> OsResult<()> {
        let entry = self.lookup_entry(handle)?;
        let _op_guard = entry.op_lock.lock().unwrap_or_else(|e| e.into_inner());
        match scan_pagemap_range(
            entry.pagemap.as_raw_fd(),
            entry.base,
            entry.size,
            self.page_size,
            true,
            false,
        ) {
            ScanOutcome::Complete(_) => Ok(()),
            ScanOutcome::Error(err) => Err(OsError::Io(err)),
            ScanOutcome::Incomplete => Err(OsError::Io(std::io::Error::other(
                "PAGEMAP_SCAN stopped before the end of the watched range during reset",
            ))),
        }
    }

    fn unregister_watch(&self, handle: WatchHandle) -> OsResult<()> {
        let removed = {
            let mut guard = self.entries.lock().map_err(|_| OsError::InvalidAddress)?;
            guard.remove(&handle.id)
        };
        if removed.is_none() {
            return Err(OsError::InvalidAddress);
        }
        // Dropping `removed` here (outside `self.entries`) runs `LinuxWatchEntry::drop`,
        // calling `UFFDIO_UNREGISTER` and closing the per-watch `uffd` once no in-flight
        // scan still holds a clone of the `Arc`.
        Ok(())
    }
}

pub(super) enum ScanOutcome {
    Complete(Vec<usize>),
    Incomplete,
    Error(std::io::Error),
}

fn open_pagemap() -> OsResult<OwnedFd> {
    loop {
        // SAFETY: `c"/proc/self/pagemap"` is a static NUL-terminated path and
        // `O_RDONLY | O_CLOEXEC` does not take a mode argument.
        let fd = unsafe {
            libc::open(
                c"/proc/self/pagemap".as_ptr(),
                libc::O_RDONLY | libc::O_CLOEXEC,
            )
        };
        if fd < 0 {
            let err = std::io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::EINTR) {
                continue;
            }
            return Err(classify_pagemap_open_error(err));
        }
        // SAFETY: `fd >= 0` was freshly opened by `libc::open` and is uniquely owned here.
        return Ok(unsafe { OwnedFd::from_raw_fd(fd) });
    }
}

fn negotiate_uffd_api(uffd: &OwnedFd) -> OsResult<()> {
    let mut api = UffdioApi {
        api: UFFD_API,
        features: REQUIRED_UFFD_FEATURES,
        ioctls: 0,
    };
    loop {
        // SAFETY: `uffd` is a freshly created userfaultfd and `api` is valid mutable storage.
        let rc = unsafe { libc::ioctl(uffd.as_raw_fd(), UFFDIO_API, &mut api as *mut UffdioApi) };
        if rc < 0 {
            let err = std::io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::EINTR) {
                continue;
            }
            return Err(classify_uffd_api_error(err));
        }
        break;
    }

    if (api.features & REQUIRED_UFFD_FEATURES) != REQUIRED_UFFD_FEATURES
        || (api.ioctls & UFFD_API_REQUIRED_IOCTLS) != UFFD_API_REQUIRED_IOCTLS
    {
        return Err(OsError::Unsupported(
            "kernel userfaultfd lacks UFFD_FEATURE_WP_ASYNC or required register ioctls (requires Linux >= 6.7)",
        ));
    }
    Ok(())
}

fn register_uffd_range(uffd: &OwnedFd, base: usize, size: usize) -> OsResult<()> {
    let mut reg = UffdioRegister {
        range: UffdioRange {
            start: base as u64,
            len: size as u64,
        },
        mode: UFFDIO_REGISTER_MODE_WP,
        ioctls: 0,
    };
    loop {
        // SAFETY: `uffd` completed `UFFDIO_API` handshake and `reg` is valid mutable storage.
        let rc = unsafe {
            libc::ioctl(
                uffd.as_raw_fd(),
                UFFDIO_REGISTER,
                &mut reg as *mut UffdioRegister,
            )
        };
        if rc < 0 {
            let err = std::io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::EINTR) {
                continue;
            }
            return Err(classify_uffd_register_error(err));
        }
        break;
    }

    if reg.ioctls == 0 {
        return Err(OsError::Unsupported(
            "UFFDIO_REGISTER_MODE_WP reported no supported ioctls for watched range",
        ));
    }
    Ok(())
}

fn scan_pagemap_range(
    pagemap_fd: libc::c_int,
    range_start: usize,
    range_size: usize,
    page_size: usize,
    reset: bool,
    collect_pages: bool,
) -> ScanOutcome {
    // Always pass a non-empty `regions` buffer even when `collect_pages == false` (reset or
    // probe): older unpatched 6.7–6.12 kernels could dereference a NULL bounce buffer on
    // `vec_len == 0` error/backout paths (CVE-2025-40009).
    const BATCH_REGIONS: usize = 256;

    let Some(range_end) = range_start.checked_add(range_size) else {
        return ScanOutcome::Incomplete;
    };
    let mut regions = [PageRegion::default(); BATCH_REGIONS];
    let mut dirty = Vec::new();
    let mut cursor = range_start as u64;
    let end = range_end as u64;
    let flags = PM_SCAN_CHECK_WPASYNC | if reset { PM_SCAN_WP_MATCHING } else { 0 };

    while cursor < end {
        let mut arg = PmScanArg {
            size: size_of::<PmScanArg>() as u64,
            flags,
            start: cursor,
            end,
            walk_end: 0,
            vec: regions.as_mut_ptr() as u64,
            vec_len: regions.len() as u64,
            max_pages: 0,
            // Exclude read-only shared zero pages (`PAGE_IS_PFNZERO`) so reading untouched
            // pages does not trigger false positives; any write CoWs to a private non-zero PFN.
            category_inverted: PAGE_IS_PFNZERO,
            category_mask: PAGE_IS_WRITTEN | PAGE_IS_PFNZERO,
            category_anyof_mask: 0,
            return_mask: PAGE_IS_WRITTEN,
        };

        let rc = loop {
            // SAFETY: `pagemap_fd` is a valid `/proc/self/pagemap` fd, `arg.size` matches
            // `size_of::<PmScanArg>()`, and `regions` provides valid writable storage for
            // `BATCH_REGIONS` `PageRegion` structs for the duration of the ioctl.
            let ret = unsafe { libc::ioctl(pagemap_fd, PAGEMAP_SCAN, &mut arg as *mut PmScanArg) };
            if ret < 0 {
                let err = std::io::Error::last_os_error();
                if err.raw_os_error() == Some(libc::EINTR) {
                    continue;
                }
                return ScanOutcome::Error(err);
            }
            break ret;
        };

        let count = rc as usize;
        if count > regions.len() {
            return ScanOutcome::Incomplete;
        }

        let Ok(walk_end_usize) = usize::try_from(arg.walk_end) else {
            return ScanOutcome::Incomplete;
        };
        if arg.walk_end <= cursor || arg.walk_end > end || !walk_end_usize.is_multiple_of(page_size)
        {
            return ScanOutcome::Incomplete;
        }

        if collect_pages
            && !append_dirty_regions(
                &regions[..count],
                cursor,
                arg.walk_end,
                page_size,
                &mut dirty,
            )
        {
            return ScanOutcome::Incomplete;
        }

        cursor = arg.walk_end;
    }

    if cursor != end {
        return ScanOutcome::Incomplete;
    }
    ScanOutcome::Complete(dirty)
}

pub(super) fn append_dirty_regions(
    regions: &[PageRegion],
    batch_start: u64,
    batch_end: u64,
    page_size: usize,
    out: &mut Vec<usize>,
) -> bool {
    for region in regions {
        if (region.categories & PAGE_IS_WRITTEN) == 0 {
            continue;
        }
        if region.start < batch_start || region.end > batch_end || region.start >= region.end {
            return false;
        }
        let Ok(mut addr) = usize::try_from(region.start) else {
            return false;
        };
        let Ok(reg_end) = usize::try_from(region.end) else {
            return false;
        };
        if !addr.is_multiple_of(page_size) || !reg_end.is_multiple_of(page_size) {
            return false;
        }
        while addr < reg_end {
            out.push(addr);
            let Some(next) = addr.checked_add(page_size) else {
                return false;
            };
            addr = next;
        }
    }
    true
}

pub(super) fn all_pages_in_range(
    range_start: usize,
    range_size: usize,
    page_size: usize,
) -> Vec<usize> {
    let page_count = range_size / page_size;
    let mut pages = Vec::with_capacity(page_count);
    let mut addr = range_start;
    for _ in 0..page_count {
        pages.push(addr);
        addr = addr.saturating_add(page_size);
    }
    pages
}

pub(super) fn finish_scan_or_fallback_all_pages(
    outcome: ScanOutcome,
    range_start: usize,
    range_size: usize,
    page_size: usize,
) -> Vec<usize> {
    match outcome {
        ScanOutcome::Complete(pages) => pages,
        // Never lose a write silently: on any scan error or short walk, conservatively
        // report every page in the requested range as written.
        ScanOutcome::Incomplete | ScanOutcome::Error(_) => {
            all_pages_in_range(range_start, range_size, page_size)
        }
    }
}

pub(super) fn classify_uffd_open_error(err: std::io::Error) -> OsError {
    match err.raw_os_error() {
        Some(libc::ENOSYS) => OsError::Unsupported("kernel does not implement userfaultfd(2)"),
        Some(libc::EPERM | libc::EACCES) => OsError::Unsupported(
            "userfaultfd(2) refused by vm.unprivileged_userfaultfd, seccomp, or security policy",
        ),
        Some(libc::EINVAL) => OsError::Unsupported(
            "kernel does not support UFFD_USER_MODE_ONLY (requires Linux >= 6.7)",
        ),
        _ => OsError::Io(err),
    }
}

pub(super) fn classify_uffd_api_error(err: std::io::Error) -> OsError {
    match err.raw_os_error() {
        Some(libc::EINVAL | libc::EOPNOTSUPP | libc::ENOTTY | libc::ENOSYS) => {
            OsError::Unsupported(
                "kernel does not support UFFD_FEATURE_WP_ASYNC (requires Linux >= 6.7)",
            )
        }
        Some(libc::EPERM | libc::EACCES) => {
            OsError::Unsupported("UFFDIO_API refused by kernel security policy")
        }
        _ => OsError::Io(err),
    }
}

pub(super) fn classify_uffd_register_error(err: std::io::Error) -> OsError {
    match err.raw_os_error() {
        Some(libc::EINVAL | libc::EOPNOTSUPP | libc::ENOSYS | libc::EPERM | libc::EACCES) => {
            OsError::Unsupported(
                "UFFDIO_REGISTER_MODE_WP unsupported for this kernel or mapping/page type",
            )
        }
        Some(libc::ENOMEM) => OsError::InvalidAddress,
        _ => OsError::Io(err),
    }
}

pub(super) fn classify_pagemap_open_error(err: std::io::Error) -> OsError {
    match err.raw_os_error() {
        Some(
            libc::ENOENT | libc::EACCES | libc::EPERM | libc::ENOSYS | libc::ENOTDIR | libc::EROFS,
        ) => OsError::Unsupported("unable to open /proc/self/pagemap for PAGEMAP_SCAN"),
        _ => OsError::Io(err),
    }
}

pub(super) fn classify_pagemap_scan_probe_error(err: std::io::Error) -> OsError {
    match err.raw_os_error() {
        Some(libc::ENOTTY | libc::EINVAL | libc::ENOSYS | libc::EOPNOTSUPP) => {
            OsError::Unsupported(
                "kernel does not support PAGEMAP_SCAN with PM_SCAN_WP_MATCHING | PM_SCAN_CHECK_WPASYNC (requires Linux >= 6.7)",
            )
        }
        Some(libc::EPERM | libc::EACCES) => OsError::Unsupported(
            "PAGEMAP_SCAN rejected region (PM_SCAN_CHECK_WPASYNC failed or pagemap access denied)",
        ),
        _ => OsError::Io(err),
    }
}
