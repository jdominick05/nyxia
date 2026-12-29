use std::collections::BTreeSet;
use std::ffi::c_void;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, RwLock};

use crate::error::OsError;
use crate::memory::{ALLOCATION_GRANULARITY, HostMemory, MemoryProtection, VirtualRegion};
use crate::watch::{PageWatch, WatchCallback, WatchHandle};

use super::memory::LinuxMemory;
#[cfg(target_pointer_width = "64")]
use super::memory::{GUEST_GPU_VA_CEILING, compute_below_ceiling_hint, is_within_guest_va_limit};
use super::uapi::{PAGE_IS_WRITTEN, PageRegion};
use super::watch::{
    LinuxPageWatch, ScanOutcome, all_pages_in_range, append_dirty_regions,
    classify_pagemap_open_error, classify_pagemap_scan_probe_error, classify_uffd_api_error,
    classify_uffd_open_error, classify_uffd_register_error, finish_scan_or_fallback_all_pages,
};

#[cfg(target_pointer_width = "64")]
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

#[cfg(target_pointer_width = "64")]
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

#[cfg(target_pointer_width = "64")]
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

#[cfg(target_pointer_width = "64")]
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

fn reserve_and_commit_pages(mem: &LinuxMemory, min_pages: usize) -> (VirtualRegion, usize) {
    let page = mem.page_size();
    assert!(page >= 4096 && page.is_power_of_two());
    let bytes = min_pages
        .checked_mul(page)
        .expect("page count overflow")
        .div_ceil(ALLOCATION_GRANULARITY)
        .checked_mul(ALLOCATION_GRANULARITY)
        .expect("region size overflow");
    let region = mem.reserve_watched(bytes, 0).expect("reserve_watched");
    assert!(region.is_write_watched());
    mem.commit(&region, 0, bytes, MemoryProtection::ReadWrite)
        .expect("commit ReadWrite");
    (region, page)
}

fn try_register_or_skip(
    watch: &LinuxPageWatch,
    region: &VirtualRegion,
    callback: Option<WatchCallback>,
    test_name: &str,
) -> Option<WatchHandle> {
    match watch.register_watch(region, callback) {
        Ok(handle) => Some(handle),
        Err(OsError::Unsupported(reason)) => {
            eprintln!("skipping {test_name}: kernel refused Linux PageWatch ({reason})");
            None
        }
        Err(other) => {
            panic!("{test_name}: unexpected non-Unsupported register_watch error: {other:?}")
        }
    }
}

/// Coordinates descriptor-close assertions against concurrent live watch tests in the same
/// test binary: regular live watch tests take a shared read lock (running in parallel), while
/// `linux_page_watch_drop_closes_descriptor` takes an exclusive write lock briefly so another
/// watch test cannot immediately reuse the just-closed `userfaultfd` or `pagemap` fd number.
static LIVE_WATCH_FD_GATE: RwLock<()> = RwLock::new(());

fn is_fd_closed_or_reassigned_away_from(fd: libc::c_int, expected_link_substr: &str) -> bool {
    // SAFETY: `F_GETFD` takes no pointer arguments and returns `-1` with `EBADF` when closed.
    let rc = unsafe { libc::fcntl(fd, libc::F_GETFD) };
    if rc == -1 {
        return std::io::Error::last_os_error().raw_os_error() == Some(libc::EBADF);
    }
    // If an unrelated parallel test opened a different resource that reused the exact fd slot,
    // verify `/proc/self/fd/<fd>` no longer points at the original descriptor kind.
    match std::fs::read_link(format!("/proc/self/fd/{fd}")) {
        Ok(link) => !link.to_string_lossy().contains(expected_link_substr),
        Err(_) => true,
    }
}

fn write_all_fd(fd: libc::c_int, buf: &[u8]) {
    let mut written = 0usize;
    while written < buf.len() {
        // SAFETY: `buf[written..]` is valid readable memory of length `buf.len() - written`.
        let n = unsafe {
            libc::write(
                fd,
                buf[written..].as_ptr().cast::<c_void>(),
                buf.len() - written,
            )
        };
        if n < 0 {
            let err = std::io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::EINTR) {
                continue;
            }
            panic!("pipe write failed: {err}");
        }
        assert!(n > 0, "unexpected zero-length pipe write");
        written += n as usize;
    }
}

unsafe fn read_exact_raw(fd: libc::c_int, dst: *mut u8, len: usize) {
    let mut got = 0usize;
    while got < len {
        // SAFETY: caller guarantees `[dst, dst + len)` is committed writable memory.
        let n = unsafe { libc::read(fd, dst.add(got).cast::<c_void>(), len - got) };
        if n < 0 {
            let err = std::io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::EINTR) {
                continue;
            }
            panic!("pipe read into watched memory failed: {err}");
        }
        assert!(n > 0, "unexpected EOF on pipe read");
        got += n as usize;
    }
}

#[test]
fn linux_page_watch_error_classification_maps_missing_capabilities_to_unsupported() {
    for errno in [libc::ENOSYS, libc::EPERM, libc::EACCES, libc::EINVAL] {
        assert!(matches!(
            classify_uffd_open_error(std::io::Error::from_raw_os_error(errno)),
            OsError::Unsupported(_)
        ));
    }
    assert!(matches!(
        classify_uffd_open_error(std::io::Error::from_raw_os_error(libc::EMFILE)),
        OsError::Io(_)
    ));

    for errno in [
        libc::EINVAL,
        libc::EOPNOTSUPP,
        libc::ENOTTY,
        libc::ENOSYS,
        libc::EPERM,
        libc::EACCES,
    ] {
        assert!(matches!(
            classify_uffd_api_error(std::io::Error::from_raw_os_error(errno)),
            OsError::Unsupported(_)
        ));
    }

    for errno in [
        libc::EINVAL,
        libc::EOPNOTSUPP,
        libc::ENOSYS,
        libc::EPERM,
        libc::EACCES,
    ] {
        assert!(matches!(
            classify_uffd_register_error(std::io::Error::from_raw_os_error(errno)),
            OsError::Unsupported(_)
        ));
    }
    assert!(matches!(
        classify_uffd_register_error(std::io::Error::from_raw_os_error(libc::ENOMEM)),
        OsError::InvalidAddress
    ));
    assert!(matches!(
        classify_uffd_register_error(std::io::Error::from_raw_os_error(libc::EBUSY)),
        OsError::Io(_)
    ));

    for errno in [
        libc::ENOENT,
        libc::EACCES,
        libc::EPERM,
        libc::ENOSYS,
        libc::ENOTDIR,
        libc::EROFS,
    ] {
        assert!(matches!(
            classify_pagemap_open_error(std::io::Error::from_raw_os_error(errno)),
            OsError::Unsupported(_)
        ));
    }

    for errno in [
        libc::ENOTTY,
        libc::EINVAL,
        libc::ENOSYS,
        libc::EOPNOTSUPP,
        libc::EPERM,
        libc::EACCES,
    ] {
        assert!(matches!(
            classify_pagemap_scan_probe_error(std::io::Error::from_raw_os_error(errno)),
            OsError::Unsupported(_)
        ));
    }
}

#[test]
fn linux_page_watch_scan_fallback_reports_whole_range_on_error_or_short_walk() {
    for page in [4096usize, 16 * 1024, 64 * 1024] {
        let base = 0x2000_0000usize;
        let size = page * 4;
        let expected = vec![base, base + page, base + page * 2, base + page * 3];

        assert_eq!(all_pages_in_range(base, size, page), expected);
        assert_eq!(
            finish_scan_or_fallback_all_pages(ScanOutcome::Incomplete, base, size, page),
            expected
        );
        assert_eq!(
            finish_scan_or_fallback_all_pages(
                ScanOutcome::Error(std::io::Error::from_raw_os_error(libc::EPERM)),
                base,
                size,
                page,
            ),
            expected
        );

        let mut expanded = Vec::new();
        let ok = append_dirty_regions(
            &[
                PageRegion {
                    start: (base + page) as u64,
                    end: (base + page * 3) as u64,
                    categories: PAGE_IS_WRITTEN,
                },
                PageRegion {
                    start: (base + page * 3) as u64,
                    end: (base + page * 4) as u64,
                    categories: 0,
                },
            ],
            base as u64,
            (base + size) as u64,
            page,
            &mut expanded,
        );
        assert!(ok);
        assert_eq!(expanded, vec![base + page, base + page * 2]);

        // Misaligned or out-of-bounds kernel region triggers failure -> caller falls back.
        let mut bad = Vec::new();
        assert!(!append_dirty_regions(
            &[PageRegion {
                start: (base + 1) as u64,
                end: (base + page) as u64,
                categories: PAGE_IS_WRITTEN,
            }],
            base as u64,
            (base + size) as u64,
            page,
            &mut bad,
        ));
    }
}

#[test]
fn linux_page_watch_fallback_when_registration_refused() {
    let _gate = LIVE_WATCH_FD_GATE.read().unwrap_or_else(|e| e.into_inner());
    let mem = LinuxMemory::new();
    let (region, page) = reserve_and_commit_pages(&mem, 4);

    // 1. Refused userfaultfd creation (seccomp / vm.unprivileged_userfaultfd / old kernel)
    //    must end in `OsError::Unsupported` with zero entries and zero open descriptors.
    for errno in [libc::EPERM, libc::EACCES, libc::ENOSYS, libc::EINVAL] {
        let watch = LinuxPageWatch::with_injected_open_errno(errno);
        assert!(matches!(
            watch.register_watch(&region, None),
            Err(OsError::Unsupported(_))
        ));
        assert_eq!(watch.entry_count(), 0);
        assert!(watch.pagemap_raw_fd().is_none());
    }

    // 2. Non-watched reservations are rejected with InvalidArgument.
    let plain = mem.reserve(ALLOCATION_GRANULARITY, 0).unwrap();
    assert!(!plain.is_write_watched());
    let watch = LinuxPageWatch::new();
    assert!(matches!(
        watch.register_watch(&plain, None),
        Err(OsError::InvalidArgument(_))
    ));
    mem.free(plain).unwrap();

    // 3. Real kernel refusal on an unsupported mapping type (write-sealed read-only memfd,
    //    which has `!VM_MAYWRITE` so `UFFDIO_REGISTER_MODE_WP` returns `EINVAL`).
    // SAFETY: static NUL-terminated name with valid memfd flags.
    let raw_memfd = unsafe {
        libc::memfd_create(
            c"nyxia-sealed".as_ptr(),
            libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING,
        )
    };
    if raw_memfd < 0 {
        eprintln!(
            "skipping sealed-mapping refusal check: memfd_create failed ({})",
            std::io::Error::last_os_error()
        );
    } else {
        // SAFETY: `raw_memfd >= 0` is uniquely owned here.
        let memfd = unsafe { OwnedFd::from_raw_fd(raw_memfd) };
        let map_len = ALLOCATION_GRANULARITY.max(page);
        let len_off = libc::off_t::try_from(map_len).unwrap();
        // SAFETY: sizing our freshly created memfd and sealing it against writes.
        let sealed_ok = unsafe { libc::ftruncate(memfd.as_raw_fd(), len_off) } == 0
            && unsafe { libc::fcntl(memfd.as_raw_fd(), libc::F_ADD_SEALS, libc::F_SEAL_WRITE) }
                == 0;
        if !sealed_ok {
            eprintln!(
                "skipping sealed-mapping refusal check: ftruncate/F_SEAL_WRITE failed ({})",
                std::io::Error::last_os_error()
            );
        } else {
            // SAFETY: mapping our write-sealed memfd read-only shared (`!VM_MAYWRITE`).
            let raw_map = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    map_len,
                    libc::PROT_READ,
                    libc::MAP_SHARED,
                    memfd.as_raw_fd(),
                    0,
                )
            };
            assert_ne!(raw_map, libc::MAP_FAILED);
            let sealed_region = VirtualRegion::from_raw(raw_map as usize, map_len, true);
            assert!(matches!(
                watch.register_watch(&sealed_region, None),
                Err(OsError::Unsupported(_))
            ));
            assert_eq!(watch.entry_count(), 0);
            // SAFETY: `raw_map` was returned by `mmap(..., map_len, ...)` above.
            unsafe { libc::munmap(raw_map, map_len) };
        }
    }

    mem.free(region).unwrap();
}

#[test]
fn linux_page_watch_write_seen_once_and_not_again() {
    let _gate = LIVE_WATCH_FD_GATE.read().unwrap_or_else(|e| e.into_inner());
    let mem = LinuxMemory::new();
    let watch = LinuxPageWatch::new();
    let (region, page) = reserve_and_commit_pages(&mem, 8);

    let cb_hits = Arc::new(AtomicUsize::new(0));
    let cb_hits_clone = Arc::clone(&cb_hits);
    let Some(handle) = try_register_or_skip(
        &watch,
        &region,
        Some(Arc::new(move |_| {
            cb_hits_clone.fetch_add(1, Ordering::Relaxed);
        })),
        "linux_page_watch_write_seen_once_and_not_again",
    ) else {
        mem.free(region).unwrap();
        return;
    };

    // Freshly registered region starts clean.
    assert!(watch.poll_dirty_pages(&handle, false).unwrap().is_empty());

    // Pure read of an untouched zero page must not mark the page written.
    // SAFETY: page 0 is committed ReadWrite.
    let zero = unsafe { std::ptr::read_volatile(region.as_ptr()) };
    assert_eq!(zero, 0);
    assert!(watch.poll_dirty_pages(&handle, false).unwrap().is_empty());

    let p1 = region.base() + page;
    let p5 = region.base() + page * 5;
    // SAFETY: pages 1 and 5 are committed ReadWrite inside `region`.
    unsafe {
        *(p1 as *mut u8) = 0xA1;
        *(p5 as *mut u8) = 0xB5;
    }

    // Non-resetting poll sees both pages without clearing them.
    let peek1: BTreeSet<usize> = watch
        .poll_dirty_pages(&handle, false)
        .unwrap()
        .into_iter()
        .collect();
    let expected: BTreeSet<usize> = [p1, p5].into_iter().collect();
    assert_eq!(peek1, expected);

    let peek2: BTreeSet<usize> = watch
        .poll_dirty_pages(&handle, false)
        .unwrap()
        .into_iter()
        .collect();
    assert_eq!(peek2, expected);

    // Resetting poll sees both pages once and clears them.
    cb_hits.store(0, Ordering::Relaxed);
    let taken: BTreeSet<usize> = watch
        .poll_dirty_pages(&handle, true)
        .unwrap()
        .into_iter()
        .collect();
    assert_eq!(taken, expected);
    assert_eq!(cb_hits.load(Ordering::Relaxed), 2);

    // Subsequent polls must be empty until written again.
    assert!(watch.poll_dirty_pages(&handle, false).unwrap().is_empty());
    assert!(watch.poll_dirty_pages(&handle, true).unwrap().is_empty());

    // Re-writing page 5 is observed once and not again.
    // SAFETY: page 5 is committed ReadWrite inside `region`.
    unsafe {
        *(p5 as *mut u8) = 0xC5;
    }
    assert_eq!(watch.poll_dirty_pages(&handle, true).unwrap(), vec![p5]);
    assert!(watch.poll_dirty_pages(&handle, false).unwrap().is_empty());

    // Decommit + re-commit + write on page 3 stays tracked.
    let p3 = region.base() + page * 3;
    mem.decommit(&region, page * 3, page).unwrap();
    mem.commit(&region, page * 3, page, MemoryProtection::ReadWrite)
        .unwrap();
    // SAFETY: page 3 was re-committed ReadWrite inside `region`.
    unsafe {
        *(p3 as *mut u8) = 0xD3;
    }
    assert_eq!(watch.poll_dirty_pages(&handle, true).unwrap(), vec![p3]);
    assert!(watch.poll_dirty_pages(&handle, false).unwrap().is_empty());

    watch.unregister_watch(handle).unwrap();
    mem.free(region).unwrap();
}

#[test]
fn linux_page_watch_write_during_scan_is_not_lost() {
    const NUM_PAGES: usize = 64;
    const ROUNDS: u64 = 32;

    let _gate = LIVE_WATCH_FD_GATE.read().unwrap_or_else(|e| e.into_inner());
    let mem = LinuxMemory::new();
    let watch = LinuxPageWatch::new();
    let (region, page) = reserve_and_commit_pages(&mem, NUM_PAGES);

    let Some(handle) = try_register_or_skip(
        &watch,
        &region,
        None,
        "linux_page_watch_write_during_scan_is_not_lost",
    ) else {
        mem.free(region).unwrap();
        return;
    };

    let base = region.base();
    // Pre-populate each page with 0 and reset so every write during the test hits an armed
    // write-protected page concurrently with `PAGEMAP_SCAN(PM_SCAN_WP_MATCHING)`.
    for i in 0..NUM_PAGES {
        // SAFETY: `i < NUM_PAGES`, every page is committed ReadWrite and page-aligned (>= 8 B).
        let slot = unsafe { &*((base + i * page) as *const AtomicU64) };
        slot.store(0, Ordering::Relaxed);
    }
    watch.reset_dirty_pages(&handle).unwrap();
    assert!(watch.poll_dirty_pages(&handle, true).unwrap().is_empty());

    let barrier = Arc::new(Barrier::new(2));
    let writer_done = Arc::new(AtomicBool::new(false));
    let b_writer = Arc::clone(&barrier);
    let done_writer = Arc::clone(&writer_done);

    let writer = std::thread::spawn(move || {
        b_writer.wait();
        for round in 1..=ROUNDS {
            for i in 0..NUM_PAGES {
                // SAFETY: `region` stays live and committed until after `writer.join()`.
                let slot = unsafe { &*((base + i * page) as *const AtomicU64) };
                slot.store(round, Ordering::Release);
            }
        }
        done_writer.store(true, Ordering::Release);
    });

    let mut shadow = [0u64; NUM_PAGES];
    barrier.wait();
    while !writer_done.load(Ordering::Acquire) {
        let dirty = watch.poll_dirty_pages(&handle, true).unwrap();
        for addr in dirty {
            let idx = (addr - base) / page;
            if idx < NUM_PAGES {
                // SAFETY: `idx < NUM_PAGES` and `region` is live and committed ReadWrite.
                let slot = unsafe { &*((base + idx * page) as *const AtomicU64) };
                shadow[idx] = slot.load(Ordering::Acquire);
            }
        }
    }

    // Join the writer before the final drain and before freeing `region`.
    writer.join().unwrap();

    // Final reset-before-read scan must observe any write that occurred during earlier scans.
    let final_dirty = watch.poll_dirty_pages(&handle, true).unwrap();
    for addr in final_dirty {
        let idx = (addr - base) / page;
        if idx < NUM_PAGES {
            // SAFETY: `idx < NUM_PAGES` and `region` is live and committed ReadWrite.
            let slot = unsafe { &*((base + idx * page) as *const AtomicU64) };
            shadow[idx] = slot.load(Ordering::Acquire);
        }
    }

    for (idx, &observed) in shadow.iter().enumerate() {
        assert_eq!(
            observed, ROUNDS,
            "page {idx} lost a concurrent write during scan (observed={observed}, expected={ROUNDS})"
        );
    }

    watch.unregister_watch(handle).unwrap();
    mem.free(region).unwrap();
}

#[test]
fn linux_page_watch_partial_take_leaves_rest_dirty() {
    let _gate = LIVE_WATCH_FD_GATE.read().unwrap_or_else(|e| e.into_inner());
    let mem = LinuxMemory::new();
    let watch = LinuxPageWatch::new();
    let (region, page) = reserve_and_commit_pages(&mem, 8);

    let Some(handle) = try_register_or_skip(
        &watch,
        &region,
        None,
        "linux_page_watch_partial_take_leaves_rest_dirty",
    ) else {
        mem.free(region).unwrap();
        return;
    };

    let p1 = region.base() + page;
    let p6 = region.base() + page * 6;
    // SAFETY: pages 0..8 are committed ReadWrite inside `region`.
    unsafe {
        *(p1 as *mut u8) = 0x11;
        *(p6 as *mut u8) = 0x66;
    }

    // Atomic partial take of [0..4*page) returns page 1 and leaves page 6 dirty.
    assert_eq!(
        watch
            .poll_dirty_pages_in_range(&handle, 0, page * 4, true)
            .unwrap(),
        vec![p1]
    );
    assert!(
        watch
            .poll_dirty_pages_in_range(&handle, 0, page * 4, false)
            .unwrap()
            .is_empty()
    );
    assert_eq!(watch.poll_dirty_pages(&handle, false).unwrap(), vec![p6]);

    // Atomic partial take of [4*page..8*page) returns page 6 and clears the rest.
    assert_eq!(
        watch
            .poll_dirty_pages_in_range(&handle, page * 4, page * 4, true)
            .unwrap(),
        vec![p6]
    );
    assert!(watch.poll_dirty_pages(&handle, false).unwrap().is_empty());

    // Invalid subranges fail cleanly.
    assert!(matches!(
        watch.poll_dirty_pages_in_range(&handle, 0, 0, true),
        Err(OsError::InvalidArgument(_))
    ));
    assert!(matches!(
        watch.poll_dirty_pages_in_range(&handle, 1, page, true),
        Err(OsError::InvalidArgument(_))
    ));
    assert!(matches!(
        watch.poll_dirty_pages_in_range(&handle, region.size(), page, true),
        Err(OsError::InvalidAddress)
    ));

    watch.unregister_watch(handle).unwrap();
    mem.free(region).unwrap();
}

#[test]
fn linux_page_watch_kernel_read_into_watched_memory_is_seen() {
    let _gate = LIVE_WATCH_FD_GATE.read().unwrap_or_else(|e| e.into_inner());
    let mem = LinuxMemory::new();
    let watch = LinuxPageWatch::new();
    let (region, page) = reserve_and_commit_pages(&mem, 8);

    let Some(handle) = try_register_or_skip(
        &watch,
        &region,
        None,
        "linux_page_watch_kernel_read_into_watched_memory_is_seen",
    ) else {
        mem.free(region).unwrap();
        return;
    };

    let mut fds = [-1 as libc::c_int; 2];
    // SAFETY: `fds` holds two writable `c_int` slots for `pipe2`.
    assert_eq!(unsafe { libc::pipe2(fds.as_mut_ptr(), libc::O_CLOEXEC) }, 0);
    // SAFETY: both descriptors were freshly created by `pipe2`.
    let read_end = unsafe { OwnedFd::from_raw_fd(fds[0]) };
    let write_end = unsafe { OwnedFd::from_raw_fd(fds[1]) };

    let p2 = region.base() + page * 2;
    let payload_a = [0x42u8; 32];
    write_all_fd(write_end.as_raw_fd(), &payload_a);

    // Sub-case A: kernel `read()` into a freshly committed, unpopulated watched page.
    // SAFETY: `p2..p2+32` is committed ReadWrite inside `region`.
    unsafe { read_exact_raw(read_end.as_raw_fd(), p2 as *mut u8, payload_a.len()) };
    // SAFETY: `p2..p2+32` was just filled by `read()`.
    let observed_a = unsafe { std::slice::from_raw_parts(p2 as *const u8, payload_a.len()) };
    assert_eq!(observed_a, &payload_a);
    assert_eq!(watch.poll_dirty_pages(&handle, true).unwrap(), vec![p2]);
    assert!(watch.poll_dirty_pages(&handle, false).unwrap().is_empty());

    // Sub-case B: kernel `read()` into an already-populated, write-protected page (`uffd-wp` set).
    let payload_b = [0x99u8; 32];
    write_all_fd(write_end.as_raw_fd(), &payload_b);

    // SAFETY: `p2..p2+32` is committed ReadWrite and currently async-WP-armed.
    unsafe { read_exact_raw(read_end.as_raw_fd(), p2 as *mut u8, payload_b.len()) };
    // SAFETY: `p2..p2+32` was just filled by `read()`.
    let observed_b = unsafe { std::slice::from_raw_parts(p2 as *const u8, payload_b.len()) };
    assert_eq!(observed_b, &payload_b);
    assert_eq!(watch.poll_dirty_pages(&handle, true).unwrap(), vec![p2]);
    assert!(watch.poll_dirty_pages(&handle, false).unwrap().is_empty());

    drop(read_end);
    drop(write_end);
    watch.unregister_watch(handle).unwrap();
    mem.free(region).unwrap();
}

#[test]
fn linux_page_watch_drop_closes_descriptor() {
    let _gate = LIVE_WATCH_FD_GATE
        .write()
        .unwrap_or_else(|e| e.into_inner());
    let mem = LinuxMemory::new();
    let (region, _page) = reserve_and_commit_pages(&mem, 4);

    // Part A: dropping `LinuxPageWatch` without `unregister_watch` closes both the
    // per-watch `userfaultfd` and the cached `/proc/self/pagemap` descriptor.
    let raw_uffd;
    let raw_pagemap;
    {
        let watch = LinuxPageWatch::new();
        let Some(handle) = try_register_or_skip(
            &watch,
            &region,
            None,
            "linux_page_watch_drop_closes_descriptor",
        ) else {
            mem.free(region).unwrap();
            return;
        };
        raw_uffd = watch
            .entry_uffd_raw_fd(&handle)
            .expect("registered entry owns a userfaultfd");
        raw_pagemap = watch
            .pagemap_raw_fd()
            .expect("registered watch caches pagemap fd");
        // SAFETY: `F_GETFD` checks descriptor liveness without modifying fd state.
        assert_ne!(unsafe { libc::fcntl(raw_uffd, libc::F_GETFD) }, -1);
        assert_ne!(unsafe { libc::fcntl(raw_pagemap, libc::F_GETFD) }, -1);
        if let Ok(link) = std::fs::read_link(format!("/proc/self/fd/{raw_uffd}")) {
            assert!(
                link.to_string_lossy().contains("userfaultfd"),
                "expected userfaultfd symlink, got {link:?}"
            );
        }
        // Drop `watch` intentionally without calling `unregister_watch`.
    }
    assert!(
        is_fd_closed_or_reassigned_away_from(raw_uffd, "userfaultfd"),
        "dropping LinuxPageWatch must close the per-watch userfaultfd"
    );
    assert!(
        is_fd_closed_or_reassigned_away_from(raw_pagemap, "pagemap"),
        "dropping LinuxPageWatch must close the cached pagemap descriptor"
    );

    // Part B: `unregister_watch` immediately closes the per-watch `userfaultfd`.
    let watch = LinuxPageWatch::new();
    let handle = watch.register_watch(&region, None).unwrap();
    let raw_uffd_2 = watch
        .entry_uffd_raw_fd(&handle)
        .expect("registered entry owns a userfaultfd");
    // SAFETY: `F_GETFD` checks descriptor liveness without modifying fd state.
    assert_ne!(unsafe { libc::fcntl(raw_uffd_2, libc::F_GETFD) }, -1);
    watch.unregister_watch(handle).unwrap();
    assert!(
        is_fd_closed_or_reassigned_away_from(raw_uffd_2, "userfaultfd"),
        "unregister_watch must close the per-watch userfaultfd immediately"
    );

    mem.free(region).unwrap();
}

#[test]
fn linux_page_watch_remapped_subrange_reports_whole_range_as_written() {
    let _gate = LIVE_WATCH_FD_GATE.read().unwrap_or_else(|e| e.into_inner());
    let mem = LinuxMemory::new();
    let watch = LinuxPageWatch::new();
    let (region, page) = reserve_and_commit_pages(&mem, 8);

    let Some(handle) = try_register_or_skip(
        &watch,
        &region,
        None,
        "linux_page_watch_remapped_subrange_reports_whole_range_as_written",
    ) else {
        mem.free(region).unwrap();
        return;
    };

    assert!(watch.poll_dirty_pages(&handle, false).unwrap().is_empty());

    // Replace page 4 in-place with an unregistered anonymous mapping, stripping `VM_UFFD_WP`
    // from that subrange so `PM_SCAN_CHECK_WPASYNC` aborts the scan.
    let remap_addr = region.base() + page * 4;
    // SAFETY: `[remap_addr, remap_addr + page)` lies strictly inside our own `region`.
    let mapped = unsafe {
        libc::mmap(
            remap_addr as *mut c_void,
            page,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED,
            -1,
            0,
        )
    };
    assert_eq!(mapped as usize, remap_addr);

    // Must never lose writes silently: reports every page in the region as written.
    let expected_all = all_pages_in_range(region.base(), region.size(), page);
    let reported = watch.poll_dirty_pages(&handle, true).unwrap();
    assert_eq!(reported, expected_all);

    watch.unregister_watch(handle).unwrap();
    mem.free(region).unwrap();
}
