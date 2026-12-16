use std::time::Duration;

use nyxia_os::{
    ALLOCATION_GRANULARITY, MemoryProtection, OsError, default_clock, default_memory,
    default_page_watch,
};

#[test]
fn host_memory_reserve_commit_protect_decommit_free() {
    let mem = default_memory();
    let page = mem.page_size();
    assert!(page >= 4096 && page.is_power_of_two());
    assert_eq!(mem.allocation_granularity(), ALLOCATION_GRANULARITY);

    // 256 KiB aligned to 128 KiB (> 64 KiB granularity).
    let align = 128 * 1024;
    let size = 256 * 1024;
    let region = mem.reserve(size, align).unwrap();
    assert_eq!(region.base() % align, 0);
    assert_eq!(region.size(), size);

    // Commit two pages ReadWrite, write a deterministic pattern, switch to ReadOnly, verify read.
    mem.commit(&region, 0, page * 2, MemoryProtection::ReadWrite)
        .unwrap();
    // SAFETY: first two pages of `region` were committed ReadWrite.
    unsafe {
        let ptr = region.as_mut_ptr();
        *ptr = 0xAA;
        *ptr.add(page) = 0x55;
    }

    mem.protect(&region, 0, page * 2, MemoryProtection::ReadOnly)
        .unwrap();
    // SAFETY: first two pages are committed ReadOnly.
    unsafe {
        let ptr = region.as_ptr();
        assert_eq!(*ptr, 0xAA);
        assert_eq!(*ptr.add(page), 0x55);
    }

    // Invalid unaligned or out-of-range operations fail cleanly.
    assert!(matches!(
        mem.commit(&region, 1, page, MemoryProtection::ReadWrite),
        Err(OsError::InvalidArgument(_))
    ));
    assert!(matches!(
        mem.commit(&region, size, page, MemoryProtection::ReadWrite),
        Err(OsError::InvalidAddress)
    ));

    mem.decommit(&region, 0, page * 2).unwrap();
    mem.free(region).unwrap();
}

#[test]
fn host_clock_is_monotonic() {
    let clock = default_clock();
    assert!(clock.frequency_hz() > 0);
    let t0 = clock.now_nanos();
    clock.sleep(Duration::from_millis(5));
    let t1 = clock.now_nanos();
    assert!(t1 >= t0, "clock moved backwards: {t1} < {t0}");
}

#[test]
fn page_watch_behaves_per_platform_contract() {
    let mem = default_memory();
    let watch = default_page_watch();
    let page = mem.page_size();
    let region = mem.reserve_watched(ALLOCATION_GRANULARITY, 0).unwrap();

    #[cfg(windows)]
    {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        mem.commit(&region, 0, page * 4, MemoryProtection::ReadWrite)
            .unwrap();

        let callback_hits = Arc::new(AtomicUsize::new(0));
        let hits_clone = Arc::clone(&callback_hits);
        let handle = watch
            .register_watch(
                &region,
                Some(Arc::new(move |_addr| {
                    hits_clone.fetch_add(1, Ordering::Relaxed);
                })),
            )
            .unwrap();

        // Clear any initial dirty bits, then touch page 2.
        watch.reset_dirty_pages(&handle).unwrap();
        let target_page = region.base() + page * 2;
        // SAFETY: page 2 is committed ReadWrite inside `region`.
        unsafe {
            *(target_page as *mut u8) = 0x7F;
        }

        let dirty = watch.poll_dirty_pages(&handle, true).unwrap();
        assert!(
            dirty.contains(&target_page),
            "expected dirty page {target_page:#x}, got {dirty:x?}"
        );
        assert!(callback_hits.load(Ordering::Relaxed) >= 1);

        // After reset, polling again returns empty.
        let after_reset = watch.poll_dirty_pages(&handle, false).unwrap();
        assert!(after_reset.is_empty());

        watch.unregister_watch(handle).unwrap();
    }

    #[cfg(target_os = "linux")]
    {
        let _ = page;
        assert!(matches!(
            watch.register_watch(&region, None),
            Err(OsError::Unsupported(_))
        ));
    }

    mem.free(region).unwrap();
}
