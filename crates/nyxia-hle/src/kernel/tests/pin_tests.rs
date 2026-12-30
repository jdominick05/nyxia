use super::*;
use nyxia_os::{default_clock, default_memory};
use nyxia_vfs::LooseDirVfs;

#[test]
fn pin_virtual_range_blocks_decommit_release_and_unreadable_protect_until_drop() {
    let dir = std::env::temp_dir().join(format!("nyxia-pin-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let vfs = Arc::new(LooseDirVfs::open(&dir).unwrap());
    let kernel = KernelContext::new(vfs, default_memory().into(), default_clock().into());

    let base = kernel.virtual_alloc(0, 8192, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    assert_ne!(base, 0, "commit 8 KiB");
    let pin = kernel
        .pin_virtual_range(base, 4096)
        .expect("pin first committed page");

    assert!(!kernel.virtual_free(base, 4096, MEM_DECOMMIT));
    assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);
    assert!(!kernel.virtual_free(base, 0, MEM_RELEASE));
    assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);
    assert!(kernel.virtual_protect(base, 4096, PAGE_NOACCESS).is_err());
    assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);
    assert!(
        kernel
            .virtual_protect(base, 4096, PAGE_READWRITE | PAGE_GUARD)
            .is_err()
    );
    assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);

    // Non-overlapping page remains mutable; dropping the pin unblocks the first page.
    assert!(
        kernel
            .virtual_protect(base + 4096, 4096, PAGE_READONLY)
            .is_ok()
    );
    assert!(kernel.virtual_protect(base, 4096, PAGE_READONLY).is_ok());

    drop(pin);
    assert!(kernel.virtual_protect(base, 4096, PAGE_NOACCESS).is_ok());
    assert!(kernel.virtual_free(base, 4096, MEM_DECOMMIT));
    assert!(kernel.virtual_free(base, 0, MEM_RELEASE));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn pin_virtual_range_blocks_recommit_unreadable_protect_until_drop() {
    let dir = std::env::temp_dir().join(format!("nyxia-pin-recommit-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let vfs = Arc::new(LooseDirVfs::open(&dir).unwrap());
    let kernel = KernelContext::new(vfs, default_memory().into(), default_clock().into());

    let base = kernel.virtual_alloc(0, 8192, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    assert_ne!(base, 0, "commit 8 KiB");
    let pin = kernel
        .pin_virtual_range(base, 4096)
        .expect("pin first committed page");

    // Recommit revoking readability on the pinned page must fail closed.
    assert_eq!(
        kernel.virtual_alloc(base, 4096, MEM_COMMIT, PAGE_NOACCESS),
        0
    );
    assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);
    assert_eq!(
        kernel.virtual_alloc(base, 4096, MEM_COMMIT, PAGE_READWRITE | PAGE_GUARD),
        0
    );
    assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);

    // Non-overlapping page remains mutable; readable recommit on pinned page succeeds.
    assert_eq!(
        kernel.virtual_alloc(base + 4096, 4096, MEM_COMMIT, PAGE_NOACCESS),
        base + 4096
    );
    assert_eq!(
        kernel.virtual_alloc(base, 4096, MEM_COMMIT, PAGE_READONLY),
        base
    );

    // Dropping the pin unblocks unreadable recommit.
    drop(pin);
    assert_eq!(
        kernel.virtual_alloc(base, 4096, MEM_COMMIT, PAGE_NOACCESS),
        base
    );
    assert_eq!(
        kernel.virtual_alloc(base, 4096, MEM_COMMIT, PAGE_READWRITE | PAGE_GUARD),
        base
    );
    assert!(kernel.virtual_free(base, 0, MEM_RELEASE));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn pin_virtual_range_writable_rejects_readonly_uncommitted_and_blocks_revoke_until_drop() {
    let dir = std::env::temp_dir().join(format!("nyxia-pin-writable-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let vfs = Arc::new(LooseDirVfs::open(&dir).unwrap());
    let kernel = KernelContext::new(vfs, default_memory().into(), default_clock().into());

    let base = kernel.virtual_alloc(0, 12288, MEM_RESERVE, PAGE_NOACCESS);
    assert_ne!(base, 0);
    // Uncommitted pages cannot be writable-pinned.
    assert!(kernel.pin_virtual_range_writable(base, 4096).is_none());

    // Commit first page RW, second page RO, third page stays uncommitted.
    assert_eq!(
        kernel.virtual_alloc(base, 4096, MEM_COMMIT, PAGE_READWRITE),
        base
    );
    assert_eq!(
        kernel.virtual_alloc(base + 4096, 4096, MEM_COMMIT, PAGE_READONLY),
        base + 4096
    );
    assert!(
        kernel
            .pin_virtual_range_writable(base + 4096, 4096)
            .is_none()
    );
    assert!(kernel.pin_virtual_range_writable(base, 8192).is_none());

    let pin = kernel
        .pin_virtual_range_writable(base, 4096)
        .expect("pin committed RW page");

    // While held, decommit, release, VirtualProtect(RO), and recommit(RO) all fail closed.
    assert!(!kernel.virtual_free(base, 4096, MEM_DECOMMIT));
    assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);
    assert!(!kernel.virtual_free(base, 0, MEM_RELEASE));
    assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);
    assert!(kernel.virtual_protect(base, 4096, PAGE_READONLY).is_err());
    assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);
    assert_eq!(
        kernel.virtual_alloc(base, 4096, MEM_COMMIT, PAGE_READONLY),
        0
    );
    assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);
    assert!(
        kernel
            .virtual_protect(base, 4096, PAGE_READWRITE | PAGE_GUARD)
            .is_err()
    );
    assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);

    // Another writable protection (PAGE_EXECUTE_READWRITE) remains allowed.
    assert!(
        kernel
            .virtual_protect(base, 4096, PAGE_EXECUTE_READWRITE)
            .is_ok()
    );

    // After drop, VirtualProtect(RO) and VirtualFree succeed.
    drop(pin);
    assert!(kernel.virtual_protect(base, 4096, PAGE_READONLY).is_ok());
    assert!(kernel.virtual_free(base, 4096, MEM_DECOMMIT));
    assert!(kernel.virtual_free(base, 0, MEM_RELEASE));

    let _ = std::fs::remove_dir_all(&dir);
}

fn pin_test_kernel(label: &str) -> (Arc<KernelContext>, usize) {
    static SEQ: AtomicU64 = AtomicU64::new(1);
    let id = SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("nyxia-pin-{label}-{}-{id}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create pin test dir");
    let vfs = Arc::new(LooseDirVfs::open(&dir).expect("open pin test vfs"));
    let _ = std::fs::remove_dir_all(&dir);
    let mem: Arc<dyn HostMemory> = default_memory().into();
    let page = mem.page_size();
    let kernel = KernelContext::new(vfs, mem, default_clock().into());
    (kernel, page)
}

#[test]
fn release_decommit_and_protect_overlap_pin_from_another_thread_fail() {
    let (kernel, page) = pin_test_kernel("cross-thread-overlap");
    let ledger = kernel.guest_memory_ledger();
    let base = kernel.virtual_alloc(0, 2 * page, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    assert_ne!(base, 0);
    let alloc_size = kernel
        .query_virtual_allocation(base)
        .expect("tracked allocation")
        .allocation_size;

    // 1. Readable non-import pin on a worker thread over a 64-byte sub-range in page 0.
    let pin_ready = nyxia_os::test_wait::BoundedGate::new();
    let drop_pin = nyxia_os::test_wait::BoundedGate::new();
    std::thread::scope(|s| {
        let _release_drop = drop_pin.release_guard();
        let _release_ready = pin_ready.release_guard();
        let k = Arc::clone(&kernel);
        let ready = Arc::clone(&pin_ready);
        let release = Arc::clone(&drop_pin);
        let worker = s.spawn(move || {
            let pin = k
                .pin_virtual_range(base + 128, 64)
                .expect("worker readable pin");
            ready.release();
            release.wait("hold worker readable pin");
            drop(pin);
        });

        pin_ready.wait("wait for worker readable pin");
        assert!(!kernel.virtual_free(base, 0, MEM_RELEASE));
        assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);
        assert!(!kernel.virtual_free(base, page, MEM_DECOMMIT));
        assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);
        assert!(kernel.virtual_protect(base, page, PAGE_NOACCESS).is_err());
        assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);
        assert_eq!(
            kernel.virtual_alloc(base, page, MEM_COMMIT, PAGE_NOACCESS),
            0
        );
        assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);

        // Exact byte range: page 1 does not overlap `[base + 128, base + 192)`.
        assert!(
            kernel
                .virtual_protect(base + page, page, PAGE_NOACCESS)
                .is_ok()
        );
        assert!(kernel.virtual_free(base + page, page, MEM_DECOMMIT));
        assert_eq!(
            kernel.virtual_alloc(base + page, page, MEM_COMMIT, PAGE_READWRITE),
            base + page
        );

        let snap = ledger.snapshot();
        assert_eq!(snap.other_pin_rejected_frees, 2);
        assert_eq!(snap.other_pin_rejected_bytes, (alloc_size + page) as u64);
        assert_eq!(snap.import_pin_rejected_frees, 0);

        drop_pin.release();
        worker.join().expect("worker readable pin thread");
    });

    // 2. Writable pin on a worker thread blocks revoking writability on page 0 only.
    let wpin_ready = nyxia_os::test_wait::BoundedGate::new();
    let drop_wpin = nyxia_os::test_wait::BoundedGate::new();
    std::thread::scope(|s| {
        let _release_drop = drop_wpin.release_guard();
        let _release_ready = wpin_ready.release_guard();
        let k = Arc::clone(&kernel);
        let ready = Arc::clone(&wpin_ready);
        let release = Arc::clone(&drop_wpin);
        let worker = s.spawn(move || {
            let pin = k
                .pin_virtual_range_writable(base + 128, 64)
                .expect("worker writable pin");
            ready.release();
            release.wait("hold worker writable pin");
            drop(pin);
        });

        wpin_ready.wait("wait for worker writable pin");
        assert!(kernel.virtual_protect(base, page, PAGE_READONLY).is_err());
        assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);
        assert_eq!(
            kernel.virtual_alloc(base, page, MEM_COMMIT, PAGE_READONLY),
            0
        );
        assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);
        assert!(
            kernel
                .virtual_protect(base + page, page, PAGE_READONLY)
                .is_ok()
        );
        assert!(
            kernel
                .virtual_protect(base + page, page, PAGE_READWRITE)
                .is_ok()
        );

        drop_wpin.release();
        worker.join().expect("worker writable pin thread");
    });

    // 3. Import pin on a worker thread attributes the rejected release to import pins.
    let ipin_ready = nyxia_os::test_wait::BoundedGate::new();
    let drop_ipin = nyxia_os::test_wait::BoundedGate::new();
    std::thread::scope(|s| {
        let _release_drop = drop_ipin.release_guard();
        let _release_ready = ipin_ready.release_guard();
        let k = Arc::clone(&kernel);
        let ready = Arc::clone(&ipin_ready);
        let release = Arc::clone(&drop_ipin);
        let worker = s.spawn(move || {
            let pin = k
                .pin_virtual_range_for_import(base + 128, 64)
                .expect("worker import pin");
            ready.release();
            release.wait("hold worker import pin");
            drop(pin);
        });

        ipin_ready.wait("wait for worker import pin");
        assert!(!kernel.virtual_free(base, 0, MEM_RELEASE));
        assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);
        let snap = ledger.snapshot();
        assert_eq!(snap.import_pin_rejected_frees, 1);
        assert_eq!(snap.import_pin_rejected_bytes, alloc_size as u64);

        drop_ipin.release();
        worker.join().expect("worker import pin thread");
    });

    assert!(kernel.virtual_free(base, 0, MEM_RELEASE));
    assert_eq!(get_last_error(), ERROR_SUCCESS);
}

#[test]
fn pin_drop_and_acquire_need_no_exclusive_virtual_memory_lock() {
    let (kernel, page) = pin_test_kernel("no-exclusive-lock");
    let base = kernel.virtual_alloc(0, 2 * page, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    assert_ne!(base, 0);
    let alloc_size = kernel
        .query_virtual_allocation(base)
        .expect("tracked allocation")
        .allocation_size;

    // Part 1: dropping a pin must complete while another thread holds `virtual_memory.read()`.
    let pin = kernel
        .pin_virtual_range(base, page)
        .expect("pin page before reader lock");
    let dropped_under_reader = std::thread::scope(|s| {
        let reader_held = nyxia_os::test_wait::BoundedGate::new();
        let _release_reader = reader_held.release_guard();
        let pin_dropped = nyxia_os::test_wait::BoundedGate::new();
        let _release_dropped = pin_dropped.release_guard();

        let reader_w = Arc::clone(&reader_held);
        let dropped_w = Arc::clone(&pin_dropped);
        let worker = s.spawn(move || {
            reader_w.wait("wait for virtual_memory reader before drop");
            drop(pin);
            dropped_w.release();
        });

        let vm_read = kernel
            .virtual_memory
            .read()
            .unwrap_or_else(|e| e.into_inner());
        reader_held.release();
        let finished = pin_dropped.wait_timeout(std::time::Duration::from_secs(2));
        drop(vm_read);
        worker.join().expect("pin dropper thread");
        finished
    });
    assert!(
        dropped_under_reader,
        "dropping VirtualRangePin must not require an exclusive virtual_memory lock"
    );
    assert!(kernel.virtual_free(base, page, MEM_DECOMMIT));
    assert_eq!(
        kernel.virtual_alloc(base, page, MEM_COMMIT, PAGE_READWRITE),
        base
    );

    // Part 2: acquiring a pin must also succeed while another thread holds `virtual_memory.read()`.
    let acquired_under_reader = std::thread::scope(|s| {
        let reader_held = nyxia_os::test_wait::BoundedGate::new();
        let _release_reader = reader_held.release_guard();
        let pin_acquired = nyxia_os::test_wait::BoundedGate::new();
        let _release_acquired = pin_acquired.release_guard();
        let allow_drop = nyxia_os::test_wait::BoundedGate::new();
        let _release_allow = allow_drop.release_guard();

        let k = Arc::clone(&kernel);
        let reader_w = Arc::clone(&reader_held);
        let acquired_w = Arc::clone(&pin_acquired);
        let allow_w = Arc::clone(&allow_drop);
        let worker = s.spawn(move || {
            reader_w.wait("wait for virtual_memory reader before pin");
            let pin = k
                .pin_virtual_range(base, page)
                .expect("pin must succeed concurrently with virtual_memory reader");
            acquired_w.release();
            allow_w.wait("hold pin acquired under reader");
            drop(pin);
        });

        let vm_read = kernel
            .virtual_memory
            .read()
            .unwrap_or_else(|e| e.into_inner());
        reader_held.release();
        let acquired = pin_acquired.wait_timeout(std::time::Duration::from_secs(2));
        drop(vm_read);

        if acquired {
            assert!(!kernel.virtual_free(base, 0, MEM_RELEASE));
            assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);
        }
        allow_drop.release();
        worker.join().expect("pin acquirer thread");
        acquired
    });
    assert!(
        acquired_under_reader,
        "pin_virtual_range must not require an exclusive virtual_memory lock"
    );

    assert!(kernel.virtual_free(base, 0, MEM_RELEASE));
    assert_eq!(get_last_error(), ERROR_SUCCESS);
}

#[test]
fn concurrent_pin_drop_threads_with_alloc_free_and_protect() {
    use std::sync::atomic::{AtomicU8, AtomicUsize};
    use std::time::{Duration, Instant};

    let (kernel, page) = pin_test_kernel("concurrent-stress");

    // Hold >700 long-lived import pins alongside churning transient pins across worker threads.
    const LONG_LIVED_PINS: usize = 720;
    const IMPORT_STRIDE: usize = 64;
    let import_base = kernel.virtual_alloc(
        0,
        LONG_LIVED_PINS * IMPORT_STRIDE,
        MEM_RESERVE | MEM_COMMIT,
        PAGE_READWRITE,
    );
    assert_ne!(import_base, 0);
    let long_lived: Vec<_> = (0..LONG_LIVED_PINS)
        .map(|i| {
            kernel
                .pin_virtual_range_for_import(import_base + i * IMPORT_STRIDE, IMPORT_STRIDE)
                .expect("long-lived import pin")
        })
        .collect();
    assert!(!kernel.virtual_free(import_base, 0, MEM_RELEASE));
    assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);

    const SLOTS: usize = 4;
    const PINNER_THREADS: usize = 8;
    const MUTATOR_ROUNDS: usize = 48;

    let slots: Arc<[AtomicUsize; SLOTS]> = Arc::new(std::array::from_fn(|_| {
        let addr = kernel.virtual_alloc(0, 2 * page, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        assert_ne!(addr, 0);
        AtomicUsize::new(addr)
    }));

    let start_barrier = nyxia_os::test_wait::BoundedBarrier::new(PINNER_THREADS + 1);
    let stop = Arc::new(AtomicBool::new(false));
    let active_pinners = Arc::new(AtomicUsize::new(0));
    let total_pins = Arc::new(AtomicU64::new(0));

    std::thread::scope(|s| {
        struct StopOnDrop(Arc<AtomicBool>);
        impl Drop for StopOnDrop {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }
        let _abort = start_barrier.abort_guard();
        let _stop_guard = StopOnDrop(Arc::clone(&stop));

        let mut pinners = Vec::with_capacity(PINNER_THREADS);
        for tid in 0..PINNER_THREADS {
            let k = Arc::clone(&kernel);
            let slots_t = Arc::clone(&slots);
            let barrier_t = Arc::clone(&start_barrier);
            let stop_t = Arc::clone(&stop);
            let active_t = Arc::clone(&active_pinners);
            let total_t = Arc::clone(&total_pins);
            pinners.push(s.spawn(move || {
                barrier_t.wait("start concurrent pinner");
                let mut local_pins = 0u64;
                let mut reported_active = false;
                let mut step = tid;
                while !stop_t.load(Ordering::Acquire) {
                    let addr = slots_t[step % SLOTS].load(Ordering::Acquire);
                    step = step.wrapping_add(1);
                    if addr == 0 {
                        std::thread::yield_now();
                        continue;
                    }
                    let want_writable = (step & 1) == 0;
                    let pin = if want_writable {
                        k.pin_virtual_range_writable(addr, page)
                    } else {
                        k.pin_virtual_range(addr, page)
                    };
                    if let Some(pin) = pin {
                        local_pins += 1;
                        if !reported_active {
                            reported_active = true;
                            active_t.fetch_add(1, Ordering::Release);
                        }
                        let info = k
                            .query_virtual_allocation(addr)
                            .expect("pinned allocation must stay tracked");
                        assert!(info.committed, "pinned page must stay committed");
                        if want_writable {
                            assert_eq!(
                                info.protection, PAGE_READWRITE,
                                "writable-pinned page must stay writable"
                            );
                        }
                        // SAFETY: `pin` guarantees `[addr, addr + page)` stays committed and
                        // CPU-readable (and CPU-writable when `want_writable`) until dropped.
                        // Freshly committed OS pages are zero-filled before `virtual_alloc`
                        // exposes them, so byte 0 is always 0 even across VA reuse; byte 1 is
                        // modified exclusively via `AtomicU8`.
                        unsafe {
                            let b0 = (&*(addr as *const AtomicU8)).load(Ordering::Relaxed);
                            assert_eq!(b0, 0, "pinned zero byte corrupted");
                            if want_writable {
                                AtomicU8::from_ptr((addr + 1) as *mut u8)
                                    .fetch_add(1, Ordering::Relaxed);
                            }
                        }
                        drop(pin);
                    }
                }
                total_t.fetch_add(local_pins, Ordering::Relaxed);
            }));
        }

        start_barrier.wait("start concurrent mutator");
        for round in 0..MUTATOR_ROUNDS {
            let slot_idx = round % SLOTS;
            let addr = slots[slot_idx].load(Ordering::Acquire);
            assert_ne!(addr, 0);

            if kernel.virtual_protect(addr, page, PAGE_READONLY).is_ok() {
                assert!(kernel.virtual_protect(addr, page, PAGE_READWRITE).is_ok());
            } else {
                assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);
            }

            if kernel.virtual_protect(addr, page, PAGE_NOACCESS).is_ok() {
                assert!(kernel.virtual_protect(addr, page, PAGE_READWRITE).is_ok());
            } else {
                assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);
            }

            slots[slot_idx].store(0, Ordering::Release);
            let decommitted = kernel.virtual_free(addr, page, MEM_DECOMMIT);
            if !decommitted {
                assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);
            }

            let deadline = Instant::now() + Duration::from_secs(5);
            loop {
                if kernel.virtual_free(addr, 0, MEM_RELEASE) {
                    break;
                }
                assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);
                assert!(
                    Instant::now() < deadline,
                    "timed out waiting for transient pins to drop before MEM_RELEASE"
                );
                std::thread::yield_now();
            }

            assert!(kernel.pin_virtual_range(addr, page).is_none());

            let fresh = kernel.virtual_alloc(0, 2 * page, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
            assert_ne!(fresh, 0);
            slots[slot_idx].store(fresh, Ordering::Release);
        }

        nyxia_os::test_wait::wait_until(
            Duration::from_secs(5),
            "all pinner threads acquire at least one pin",
            || active_pinners.load(Ordering::Acquire) == PINNER_THREADS,
        );
        stop.store(true, Ordering::Release);
        for h in pinners {
            h.join().expect("pinner thread");
        }
    });

    assert!(total_pins.load(Ordering::Relaxed) >= PINNER_THREADS as u64);

    for slot in slots.iter() {
        let addr = slot.load(Ordering::Acquire);
        if addr != 0 {
            assert!(kernel.virtual_free(addr, 0, MEM_RELEASE));
        }
    }
    drop(long_lived);
    assert!(kernel.virtual_free(import_base, 0, MEM_RELEASE));
    assert_eq!(kernel.allocation_count(), 0);
    assert_eq!(
        kernel
            .guest_memory_ledger()
            .snapshot()
            .private_committed_bytes,
        0
    );
}
