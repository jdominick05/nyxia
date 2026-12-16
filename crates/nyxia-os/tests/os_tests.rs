use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use nyxia_os::{
    ALLOCATION_GRANULARITY, EventResetMode, HostEvent, HostSemaphore, MemoryProtection, OsError,
    ThreadConfig, ThreadPriority, WaitResult, current_thread_name, default_clock, default_memory,
    default_page_watch, default_thread,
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

#[test]
fn host_memory_reserve_at_falls_back_gracefully_when_busy() {
    let mem = default_memory();
    let busy = mem.reserve(ALLOCATION_GRANULARITY, 0).unwrap();
    // Preferred base collides with `busy`, so `reserve_at` must fall back cleanly.
    let fallback = mem
        .reserve_at(Some(busy.base()), ALLOCATION_GRANULARITY, 0)
        .unwrap();
    assert_ne!(fallback.base(), busy.base());
    assert_eq!(fallback.base() % ALLOCATION_GRANULARITY, 0);

    // Unaligned hint also falls back cleanly to aligned allocation.
    let unaligned = mem
        .reserve_at(Some(busy.base() + 0x1000), ALLOCATION_GRANULARITY, 0)
        .unwrap();
    assert_eq!(unaligned.base() % ALLOCATION_GRANULARITY, 0);

    mem.free(unaligned).unwrap();
    mem.free(fallback).unwrap();
    mem.free(busy).unwrap();
}

#[test]
fn host_thread_spawn_join_id_and_metadata() {
    let threads = default_thread();
    assert!(threads.hardware_concurrency() >= 1);
    let main_id = threads.current_thread_id();

    let observed_id = Arc::new(AtomicU64::new(0));
    let observed_id_child = Arc::clone(&observed_id);
    let observed_name = Arc::new(std::sync::Mutex::new(None));
    let observed_name_child = Arc::clone(&observed_name);

    let handle = threads
        .spawn(
            ThreadConfig {
                name: Some("nyxia-os-worker"),
                stack_size: Some(256 * 1024),
                priority: ThreadPriority::High,
            },
            Box::new(move || {
                let t = default_thread();
                observed_id_child.store(t.current_thread_id(), Ordering::SeqCst);
                *observed_name_child.lock().unwrap() = current_thread_name();
                t.set_current_priority(ThreadPriority::Normal).unwrap();
                t.yield_now();
            }),
        )
        .unwrap();

    let spawned_id = handle.id();
    assert_ne!(spawned_id, main_id);
    handle.join().unwrap();

    assert_eq!(observed_id.load(Ordering::SeqCst), spawned_id);
    assert_eq!(
        observed_name.lock().unwrap().as_deref(),
        Some("nyxia-os-worker")
    );
}

#[test]
fn host_event_manual_auto_reset_and_timeouts() {
    // Manual-reset event stays signaled until reset().
    let manual = HostEvent::new(EventResetMode::Manual, false);
    assert!(!manual.is_signaled());
    assert_eq!(
        manual.wait_timeout(Duration::from_millis(5)),
        WaitResult::TimedOut
    );
    manual.set();
    assert!(manual.is_signaled());
    assert_eq!(manual.wait(), WaitResult::Signaled);
    assert_eq!(manual.wait_timeout(Duration::ZERO), WaitResult::Signaled);
    manual.reset();
    assert!(!manual.is_signaled());

    // Auto-reset event consumes signal once and wakes a waiting thread.
    let auto = Arc::new(HostEvent::new(EventResetMode::Auto, false));
    let auto_worker = Arc::clone(&auto);
    let threads = default_thread();
    let waiter = threads
        .spawn(
            ThreadConfig::default(),
            Box::new(move || {
                assert_eq!(
                    auto_worker.wait_timeout(Duration::from_secs(2)),
                    WaitResult::Signaled
                );
            }),
        )
        .unwrap();

    std::thread::sleep(Duration::from_millis(10));
    auto.set();
    waiter.join().unwrap();
    assert!(!auto.is_signaled());
    assert_eq!(auto.wait_timeout(Duration::ZERO), WaitResult::TimedOut);
}

#[test]
fn host_semaphore_acquire_release_and_bounds() {
    assert!(HostSemaphore::new(2, 1).is_err());
    assert!(HostSemaphore::new(0, 0).is_err());

    let sem = HostSemaphore::new(1, 2).unwrap();
    assert_eq!(sem.wait_timeout(Duration::ZERO), WaitResult::Signaled);
    assert_eq!(
        sem.wait_timeout(Duration::from_millis(5)),
        WaitResult::TimedOut
    );
    assert_eq!(sem.release(2).unwrap(), 0);
    assert!(sem.release(1).is_err());
    assert_eq!(sem.wait(), WaitResult::Signaled);
    assert_eq!(sem.wait_timeout(Duration::ZERO), WaitResult::Signaled);
    assert_eq!(sem.wait_timeout(Duration::ZERO), WaitResult::TimedOut);
}

#[cfg(target_arch = "x86_64")]
#[test]
fn host_memory_rx_executable_page_executes_clean_room_machine_code() {
    let mem = default_memory();
    let page = mem.page_size();
    let region = mem.reserve(ALLOCATION_GRANULARITY, 0).unwrap();
    mem.commit(&region, 0, page, MemoryProtection::ReadWrite)
        .unwrap();

    // Clean-room x86-64 Win64 ABI function:
    //   mov rax, rcx        (48 89 C8)
    //   add rax, 42         (48 83 C0 2A)
    //   ret                 (C3)
    const CODE: [u8; 8] = [0x48, 0x89, 0xC8, 0x48, 0x83, 0xC0, 0x2A, 0xC3];
    // SAFETY: first page of `region` is committed ReadWrite and `CODE.len() <= page`.
    unsafe {
        std::ptr::copy_nonoverlapping(CODE.as_ptr(), region.as_mut_ptr(), CODE.len());
    }

    mem.protect(&region, 0, page, MemoryProtection::ExecuteRead)
        .unwrap();

    // SAFETY: `[base, base + 8)` contains a valid `extern "win64" fn(u64) -> u64`
    // in a page protected `ExecuteRead`.
    let func: extern "win64" fn(u64) -> u64 = unsafe { std::mem::transmute(region.base()) };
    assert_eq!(func(100), 142);
    assert_eq!(func(0), 42);

    mem.free(region).unwrap();
}
