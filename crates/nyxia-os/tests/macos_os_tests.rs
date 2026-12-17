use std::sync::mpsc;
use std::time::Duration;

use nyxia_os::{
    ALLOCATION_GRANULARITY, HostMemory, MemoryProtection, OsError, OsResult, ThreadConfig,
    VirtualRegion, current_thread_name, default_clock, default_memory, default_thread,
};

fn assert_invalid_argument(label: &str, result: OsResult<()>) {
    assert!(
        matches!(result, Err(OsError::InvalidArgument(_))),
        "{label}: expected InvalidArgument, got {result:?}"
    );
}

fn assert_invalid_address(label: &str, result: OsResult<()>) {
    assert!(
        matches!(result, Err(OsError::InvalidAddress)),
        "{label}: expected InvalidAddress, got {result:?}"
    );
}

fn check_subrange_rejections(mem: &dyn HostMemory, region: &VirtualRegion, page: usize) {
    let prot = MemoryProtection::ReadWrite;

    for offset in [1usize, page / 2] {
        assert_invalid_argument(
            "commit unaligned offset",
            mem.commit(region, offset, page, prot),
        );
        assert_invalid_argument(
            "protect unaligned offset",
            mem.protect(region, offset, page, prot),
        );
        assert_invalid_argument(
            "decommit unaligned offset",
            mem.decommit(region, offset, page),
        );
    }

    for size in [1usize, page / 2] {
        assert_invalid_argument("commit unaligned size", mem.commit(region, 0, size, prot));
        assert_invalid_argument("protect unaligned size", mem.protect(region, 0, size, prot));
        assert_invalid_argument("decommit unaligned size", mem.decommit(region, 0, size));
    }

    assert_invalid_argument("commit zero size", mem.commit(region, 0, 0, prot));
    assert_invalid_argument("protect zero size", mem.protect(region, 0, 0, prot));
    assert_invalid_argument("decommit zero size", mem.decommit(region, 0, 0));

    let region_size = region.size();
    assert_invalid_address(
        "commit offset at end",
        mem.commit(region, region_size, page, prot),
    );
    assert_invalid_address(
        "protect offset at end",
        mem.protect(region, region_size, page, prot),
    );
    assert_invalid_address(
        "decommit offset at end",
        mem.decommit(region, region_size, page),
    );
    assert_invalid_address(
        "commit range beyond end",
        mem.commit(region, page, region_size, prot),
    );
    assert_invalid_address(
        "protect range beyond end",
        mem.protect(region, page, region_size, prot),
    );
    assert_invalid_address(
        "decommit range beyond end",
        mem.decommit(region, page, region_size),
    );
}

#[test]
fn page_size_invariants() {
    let mem = default_memory();
    let page = mem.page_size();
    assert!(page >= 4096 && page.is_power_of_two());
    assert_eq!(mem.allocation_granularity(), ALLOCATION_GRANULARITY);

    assert!(matches!(
        mem.reserve(0, 0),
        Err(OsError::InvalidArgument(_))
    ));
    assert!(matches!(
        mem.reserve(ALLOCATION_GRANULARITY / 2, 0),
        Err(OsError::InvalidArgument(_))
    ));
    assert!(matches!(
        mem.reserve(ALLOCATION_GRANULARITY, 4096),
        Err(OsError::InvalidArgument(_))
    ));
    assert!(matches!(
        mem.reserve(ALLOCATION_GRANULARITY, ALLOCATION_GRANULARITY * 3),
        Err(OsError::InvalidArgument(_))
    ));

    let region = mem.reserve(ALLOCATION_GRANULARITY, 0).unwrap();
    assert_eq!(region.base() % ALLOCATION_GRANULARITY, 0);
    assert_eq!(region.size(), ALLOCATION_GRANULARITY);
    mem.free(region).unwrap();
}

#[test]
fn validation_rejects_unaligned_and_oob_subranges() {
    let mem = default_memory();
    let page = mem.page_size();
    let region = mem.reserve(256 * 1024, 0).unwrap();
    check_subrange_rejections(&*mem, &region, page);
    mem.free(region).unwrap();
}

#[test]
fn reserve_commit_protect_write_read_decommit_free_roundtrip() {
    let mem = default_memory();
    let page = mem.page_size();
    let align = 128 * 1024;
    let size = 256 * 1024;
    let region = mem.reserve(size, align).unwrap();
    assert_eq!(region.base() % align, 0);
    assert_eq!(region.size(), size);

    mem.commit(&region, 0, page * 2, MemoryProtection::ReadWrite)
        .unwrap();
    // SAFETY: the first two host pages are committed ReadWrite inside `region`.
    unsafe {
        let ptr = region.as_mut_ptr();
        *ptr = 0x11;
        *ptr.add(page - 1) = 0x22;
        *ptr.add(page) = 0x33;
        *ptr.add(page * 2 - 1) = 0x44;
    }

    mem.protect(&region, 0, page * 2, MemoryProtection::ReadOnly)
        .unwrap();
    // SAFETY: the first two host pages are committed ReadOnly inside `region`.
    unsafe {
        let ptr = region.as_ptr();
        assert_eq!(*ptr, 0x11);
        assert_eq!(*ptr.add(page - 1), 0x22);
        assert_eq!(*ptr.add(page), 0x33);
        assert_eq!(*ptr.add(page * 2 - 1), 0x44);
    }

    mem.decommit(&region, 0, page * 2).unwrap();
    mem.free(region).unwrap();
}

#[test]
fn reserve_at_busy_and_unaligned_hint_fall_back() {
    let mem = default_memory();
    let busy = mem.reserve(ALLOCATION_GRANULARITY, 0).unwrap();

    let fallback = mem
        .reserve_at(Some(busy.base()), ALLOCATION_GRANULARITY, 0)
        .unwrap();
    assert_ne!(fallback.base(), busy.base());
    assert_eq!(fallback.base() % ALLOCATION_GRANULARITY, 0);

    let unaligned = mem
        .reserve_at(Some(busy.base() + 0x1000), ALLOCATION_GRANULARITY, 0)
        .unwrap();
    assert_ne!(unaligned.base(), busy.base());
    assert_eq!(unaligned.base() % ALLOCATION_GRANULARITY, 0);

    mem.free(unaligned).unwrap();
    mem.free(fallback).unwrap();
    mem.free(busy).unwrap();
}

#[test]
fn clock_monotonic_nanos_across_sleep() {
    let clock = default_clock();
    assert!(clock.frequency_hz() > 0);
    let t0 = clock.now_nanos();
    clock.sleep(Duration::from_millis(5));
    let t1 = clock.now_nanos();
    assert!(t1 >= t0, "clock moved backwards: {t1} < {t0}");
    assert!(t1 > t0, "clock did not advance after sleep: {t1} == {t0}");
}

#[test]
fn thread_name_neutral_metadata_and_long_name_preserved() {
    let threads = default_thread();
    let main_id = threads.current_thread_id();

    let (tx, rx) = mpsc::channel();
    let handle = threads
        .spawn(
            ThreadConfig {
                name: Some("nyxia-os-worker"),
                ..ThreadConfig::default()
            },
            Box::new(move || {
                let t = default_thread();
                let id = t.current_thread_id();
                let initial = current_thread_name();

                let long_ascii = format!("nyxia-os-{}", "x".repeat(96));
                t.set_current_name(&long_ascii).unwrap();
                let after_ascii = current_thread_name();

                let long_utf8 = format!("nyxia-线程-{}", "é".repeat(20));
                t.set_current_name(&long_utf8).unwrap();
                let after_utf8 = current_thread_name();

                let nul_rejected = matches!(
                    t.set_current_name("bad\0name"),
                    Err(OsError::InvalidArgument(_))
                );

                tx.send((
                    id,
                    initial,
                    long_ascii,
                    after_ascii,
                    long_utf8,
                    after_utf8,
                    nul_rejected,
                ))
                .unwrap();
            }),
        )
        .unwrap();

    let spawned_id = handle.id();
    assert_ne!(spawned_id, main_id);
    handle.join().unwrap();

    let (observed_id, initial, long_ascii, after_ascii, long_utf8, after_utf8, nul_rejected) =
        rx.recv().unwrap();
    assert_eq!(observed_id, spawned_id);
    assert_eq!(initial.as_deref(), Some("nyxia-os-worker"));
    assert_eq!(after_ascii.as_deref(), Some(long_ascii.as_str()));
    assert_eq!(after_utf8.as_deref(), Some(long_utf8.as_str()));
    assert!(nul_rejected);
}

#[cfg(target_os = "macos")]
mod macos_tests {
    use std::sync::mpsc;
    use std::time::Duration;

    use nyxia_os::{
        ALLOCATION_GRANULARITY, DarwinClock, DarwinMemory, HostClock, HostMemory, MemoryProtection,
        OsError, OsResult, ThreadConfig, current_thread_name, default_memory, default_page_watch,
        default_thread,
    };

    #[repr(C)]
    struct MachTimebaseInfo {
        numer: u32,
        denom: u32,
    }

    // SAFETY: both functions are C ABI symbols provided by Darwin libSystem,
    // which is linked by default on macOS targets.
    unsafe extern "C" {
        fn mach_absolute_time() -> u64;
        fn mach_timebase_info(info: *mut MachTimebaseInfo) -> i32;
    }

    fn assert_exec_result(prot: MemoryProtection, result: OsResult<()>) -> bool {
        match result {
            Ok(()) => true,
            Err(OsError::Unsupported(_)) => false,
            Err(OsError::Io(err))
                if matches!(err.raw_os_error(), Some(libc::EACCES) | Some(libc::EPERM)) =>
            {
                false
            }
            Err(other) => {
                panic!("unexpected executable-protection result for {prot:?}: {other:?}")
            }
        }
    }

    fn current_os_thread_name() -> String {
        let mut buf = [0 as libc::c_char; 64];
        // SAFETY: `buf` is a writable 64-byte buffer and `pthread_self()` identifies
        // the calling thread.
        let rc =
            unsafe { libc::pthread_getname_np(libc::pthread_self(), buf.as_mut_ptr(), buf.len()) };
        assert_eq!(rc, 0, "pthread_getname_np failed with {rc}");
        let bytes: Vec<u8> = buf
            .iter()
            .take_while(|&&c| c != 0)
            .map(|&c| c as u8)
            .collect();
        String::from_utf8(bytes).expect("OS thread name must be valid UTF-8")
    }

    #[test]
    fn page_size_matches_sysconf_and_is_host_granular() {
        let mem = DarwinMemory::new();
        let page = mem.page_size();
        // SAFETY: `sysconf(_SC_PAGESIZE)` takes no pointers and is always safe.
        let sys = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        assert!(sys > 0);
        assert_eq!(page, sys as usize);
        assert!(page >= 4096 && page.is_power_of_two());
        assert_eq!(mem.allocation_granularity(), ALLOCATION_GRANULARITY);
    }

    #[test]
    fn sub_host_page_ranges_rejected_without_corruption() {
        let mem = DarwinMemory::new();
        let page = mem.page_size();
        let region = mem.reserve(ALLOCATION_GRANULARITY, 0).unwrap();
        mem.commit(&region, 0, page, MemoryProtection::ReadWrite)
            .unwrap();

        let pattern = |i: usize| ((i % 249) + 3) as u8;
        // SAFETY: the first host page is committed ReadWrite inside `region`.
        unsafe {
            let ptr = region.as_mut_ptr();
            for i in 0..page {
                *ptr.add(i) = pattern(i);
            }
        }

        if page > 4096 {
            assert!(matches!(
                mem.protect(&region, 0, 4096, MemoryProtection::ReadOnly),
                Err(OsError::InvalidArgument(_))
            ));
            assert!(matches!(
                mem.commit(&region, 0, 4096, MemoryProtection::ReadWrite),
                Err(OsError::InvalidArgument(_))
            ));
            assert!(matches!(
                mem.decommit(&region, 4096, 4096),
                Err(OsError::InvalidArgument(_))
            ));
            assert!(matches!(
                mem.protect(&region, 0, 8192, MemoryProtection::ReadOnly),
                Err(OsError::InvalidArgument(_))
            ));
            assert!(matches!(
                mem.decommit(&region, 4096, page),
                Err(OsError::InvalidArgument(_))
            ));

            // SAFETY: the whole host page remains committed ReadWrite with the
            // original pattern because every rejected call touched nothing.
            unsafe {
                let ptr = region.as_ptr();
                for i in 0..page {
                    assert_eq!(*ptr.add(i), pattern(i));
                }
            }
        } else {
            assert_eq!(page, 4096);
            mem.protect(&region, 0, 4096, MemoryProtection::ReadOnly)
                .unwrap();
            // SAFETY: the first 4096-byte page is committed ReadOnly.
            unsafe {
                let ptr = region.as_ptr();
                for i in 0..4096 {
                    assert_eq!(*ptr.add(i), pattern(i));
                }
            }
            mem.decommit(&region, 0, 4096).unwrap();
            mem.commit(&region, 0, 4096, MemoryProtection::ReadWrite)
                .unwrap();
            // SAFETY: the decommitted page was re-committed ReadWrite and faults
            // in zero-filled.
            unsafe {
                let ptr = region.as_ptr();
                for i in 0..4096 {
                    assert_eq!(*ptr.add(i), 0);
                }
            }
        }

        mem.free(region).unwrap();
    }

    #[test]
    fn decommit_discards_private_anon_contents_and_keeps_neighbors() {
        let mem = DarwinMemory::new();
        let page = mem.page_size();
        let region = mem.reserve(ALLOCATION_GRANULARITY, 0).unwrap();
        mem.commit(&region, 0, page * 2, MemoryProtection::ReadWrite)
            .unwrap();

        let pattern_one = |i: usize| ((i % 250) + 1) as u8;
        let pattern_two = |i: usize| ((i % 249) + 5) as u8;
        // SAFETY: the first two host pages are committed ReadWrite inside `region`.
        unsafe {
            let ptr = region.as_mut_ptr();
            for i in 0..page {
                *ptr.add(i) = pattern_one(i);
                *ptr.add(page + i) = pattern_two(i);
            }
        }

        mem.decommit(&region, page, page).unwrap();
        mem.commit(&region, page, page, MemoryProtection::ReadWrite)
            .unwrap();

        // SAFETY: page 1 is still committed ReadWrite and page 2 was re-committed
        // ReadWrite after decommit.
        unsafe {
            let ptr = region.as_ptr();
            for i in 0..page {
                assert_eq!(*ptr.add(i), pattern_one(i));
                assert_eq!(*ptr.add(page + i), 0);
            }
        }

        mem.free(region).unwrap();
    }

    #[test]
    fn decommit_keeps_neighbors_and_allows_executable_recommit() {
        let mem = DarwinMemory::new();
        let page = mem.page_size();
        let region = mem.reserve(ALLOCATION_GRANULARITY, 0).unwrap();
        mem.commit(&region, 0, page * 2, MemoryProtection::ReadWrite)
            .unwrap();

        let neighbor = |i: usize| ((i % 250) + 1) as u8;
        let stale = |i: usize| ((i % 248) + 7) as u8;
        // SAFETY: the first two host pages are committed ReadWrite inside `region`.
        unsafe {
            let ptr = region.as_mut_ptr();
            for i in 0..page {
                *ptr.add(i) = neighbor(i);
                *ptr.add(page + i) = stale(i);
            }
        }

        // The second page may already be executable; decommit must replace it
        // cleanly regardless of its previous protection.
        let rx_before = mem.protect(&region, page, page, MemoryProtection::ExecuteRead);
        let _ = assert_exec_result(MemoryProtection::ExecuteRead, rx_before);

        mem.decommit(&region, page, page).unwrap();
        assert_eq!(region.base() % ALLOCATION_GRANULARITY, 0);
        assert_eq!(region.size(), ALLOCATION_GRANULARITY);

        let rx_after = mem.commit(&region, page, page, MemoryProtection::ExecuteRead);
        if assert_exec_result(MemoryProtection::ExecuteRead, rx_after) {
            // SAFETY: page 2 was re-committed ExecuteRead after decommit.
            unsafe {
                let ptr = region.as_ptr().add(page);
                for i in 0..page {
                    assert_eq!(*ptr.add(i), 0);
                }
            }
        } else {
            mem.commit(&region, page, page, MemoryProtection::ReadWrite)
                .unwrap();
            // SAFETY: page 2 was re-committed ReadWrite after decommit.
            unsafe {
                let ptr = region.as_ptr().add(page);
                for i in 0..page {
                    assert_eq!(*ptr.add(i), 0);
                }
            }
        }

        // SAFETY: page 1 was never decommitted and remains ReadWrite.
        unsafe {
            let ptr = region.as_ptr();
            for i in 0..page {
                assert_eq!(*ptr.add(i), neighbor(i));
            }
        }
        mem.free(region).unwrap();
    }

    #[test]
    fn reserve_at_hint_does_not_clobber_existing_mapping() {
        let mem = DarwinMemory::new();
        let page = mem.page_size();
        let busy = mem.reserve(ALLOCATION_GRANULARITY, 0).unwrap();
        mem.commit(&busy, 0, page, MemoryProtection::ReadWrite)
            .unwrap();

        let fallback = mem
            .reserve_at(Some(busy.base()), ALLOCATION_GRANULARITY, 0)
            .unwrap();
        assert_ne!(fallback.base(), busy.base());
        assert_eq!(fallback.base() % ALLOCATION_GRANULARITY, 0);
        mem.commit(&fallback, 0, page, MemoryProtection::ReadWrite)
            .unwrap();

        // SAFETY: the first host page of both live reservations is ReadWrite.
        unsafe {
            *busy.as_mut_ptr() = 0x5A;
            *fallback.as_mut_ptr() = 0xC3;
            assert_eq!(*busy.as_ptr(), 0x5A);
            assert_eq!(*fallback.as_ptr(), 0xC3);
        }

        let unaligned = mem
            .reserve_at(Some(busy.base() + 0x1000), ALLOCATION_GRANULARITY, 0)
            .unwrap();
        assert_ne!(unaligned.base(), busy.base());
        assert_eq!(unaligned.base() % ALLOCATION_GRANULARITY, 0);

        mem.free(unaligned).unwrap();
        mem.free(fallback).unwrap();
        mem.free(busy).unwrap();
    }

    #[test]
    fn execute_memory_contract_honest() {
        let mem = DarwinMemory::new();
        let page = mem.page_size();
        let region = mem.reserve(ALLOCATION_GRANULARITY, 0).unwrap();
        mem.commit(&region, 0, page * 2, MemoryProtection::ReadWrite)
            .unwrap();

        // Clean-room x86-64 stub: mov rax, rcx; add rax, 42; ret.
        const X86_64_STUB: [u8; 8] = [0x48, 0x89, 0xC8, 0x48, 0x83, 0xC0, 0x2A, 0xC3];
        let pattern_one = |i: usize| ((i % 250) + 1) as u8;
        let pattern_two = |i: usize| ((i % 251) + 3) as u8;
        // SAFETY: the first two host pages are committed ReadWrite inside `region`.
        unsafe {
            let ptr = region.as_mut_ptr();
            for (i, &b) in X86_64_STUB.iter().enumerate() {
                *ptr.add(i) = b;
            }
            for i in X86_64_STUB.len()..page {
                *ptr.add(i) = pattern_one(i);
            }
            for i in 0..page {
                *ptr.add(page + i) = pattern_two(i);
            }
        }

        let rx_result = mem.protect(&region, 0, page, MemoryProtection::ExecuteRead);
        if assert_exec_result(MemoryProtection::ExecuteRead, rx_result) {
            // SAFETY: page 0 remains mapped and was accepted as ExecuteRead.
            unsafe {
                let ptr = region.as_ptr();
                for (i, &b) in X86_64_STUB.iter().enumerate() {
                    assert_eq!(*ptr.add(i), b);
                }
                for i in X86_64_STUB.len()..page {
                    assert_eq!(*ptr.add(i), pattern_one(i));
                }
            }
            #[cfg(target_arch = "x86_64")]
            {
                // SAFETY: page 0 contains the clean-room stub and the OS accepted
                // ExecuteRead protection for it.
                let func: extern "win64" fn(u64) -> u64 =
                    unsafe { std::mem::transmute(region.base()) };
                assert_eq!(func(100), 142);
                assert_eq!(func(0), 42);
            }
        }

        let rwx_result = mem.commit(&region, page, page, MemoryProtection::ExecuteReadWrite);
        if assert_exec_result(MemoryProtection::ExecuteReadWrite, rwx_result) {
            // SAFETY: page 1 was accepted as ExecuteReadWrite and remains mapped.
            unsafe {
                let ptr = region.as_mut_ptr().add(page);
                assert_eq!(*ptr, pattern_two(0));
                *ptr = 0xEE;
                assert_eq!(*ptr, 0xEE);
                assert_eq!(*ptr.add(1), pattern_two(1));
            }
        }

        mem.free(region).unwrap();
    }

    #[test]
    fn clock_matches_mach_timebase_and_is_monotonic() {
        let mut info = MachTimebaseInfo { numer: 0, denom: 0 };
        // SAFETY: `info` is valid writable stack storage for `mach_timebase_info`.
        let rc = unsafe { mach_timebase_info(&mut info) };
        assert_eq!(rc, 0);
        assert!(info.numer > 0 && info.denom > 0);

        let to_nanos = |ticks: u64| -> u64 {
            let nanos = (u128::from(ticks) * u128::from(info.numer)) / u128::from(info.denom);
            nanos.min(u128::from(u64::MAX)) as u64
        };

        let clock = DarwinClock::new();
        let scaled = 1_000_000_000u128 * u128::from(info.denom);
        let expected_freq = ((scaled + u128::from(info.numer) / 2) / u128::from(info.numer))
            .clamp(1, u128::from(u64::MAX)) as u64;
        assert_eq!(clock.frequency_hz(), expected_freq);
        assert!(clock.frequency_hz() > 0);

        // SAFETY: `mach_absolute_time` takes no arguments and cannot fail.
        let ticks_before = unsafe { mach_absolute_time() };
        let nanos = clock.now_nanos();
        // SAFETY: `mach_absolute_time` takes no arguments and cannot fail.
        let ticks_after = unsafe { mach_absolute_time() };
        let lower = to_nanos(ticks_before);
        let upper = to_nanos(ticks_after);
        assert!(
            nanos >= lower && nanos <= upper,
            "now_nanos {nanos} outside [{lower}, {upper}]"
        );

        let t0 = clock.now_nanos();
        let ticks0 = clock.now_ticks();
        clock.sleep(Duration::from_millis(5));
        let t1 = clock.now_nanos();
        let ticks1 = clock.now_ticks();
        assert!(t1 >= t0, "clock moved backwards: {t1} < {t0}");
        assert!(t1 > t0, "clock did not advance after sleep: {t1} == {t0}");
        assert!(ticks1 > ticks0, "ticks did not advance after sleep");
    }

    #[test]
    fn page_watch_stub_returns_unsupported() {
        let mem = default_memory();
        let watch = default_page_watch();
        let region = mem.reserve_watched(ALLOCATION_GRANULARITY, 0).unwrap();
        assert_eq!(region.size(), ALLOCATION_GRANULARITY);
        assert!(!region.is_write_watched());
        assert!(matches!(
            watch.register_watch(&region, None),
            Err(OsError::Unsupported(_))
        ));
        mem.free(region).unwrap();
    }

    #[test]
    fn pthread_setname_truncates_safely() {
        let long_ascii = format!("nyxia-os-{}", "x".repeat(71));
        assert_eq!(long_ascii.len(), 80);
        let expected_ascii = long_ascii[..63].to_string();

        let utf8_name = format!("{}é{}", "a".repeat(62), "z".repeat(30));
        assert!(!utf8_name.is_char_boundary(63));
        let expected_utf8 = "a".repeat(62);

        let (tx, rx) = mpsc::channel();
        let long_ascii_in_thread = long_ascii.clone();
        let utf8_name_in_thread = utf8_name.clone();
        let handle = default_thread()
            .spawn(
                ThreadConfig {
                    name: Some(long_ascii_in_thread.as_str()),
                    ..ThreadConfig::default()
                },
                Box::new(move || {
                    let initial_os = current_os_thread_name();
                    let initial_neutral = current_thread_name();
                    let t = default_thread();
                    t.set_current_name(&utf8_name_in_thread).unwrap();
                    let utf8_os = current_os_thread_name();
                    let utf8_neutral = current_thread_name();
                    tx.send((initial_os, initial_neutral, utf8_os, utf8_neutral))
                        .unwrap();
                }),
            )
            .unwrap();

        handle.join().unwrap();
        let (initial_os, initial_neutral, utf8_os, utf8_neutral) = rx.recv().unwrap();
        assert_eq!(initial_os, expected_ascii);
        assert_eq!(initial_os.len(), 63);
        assert_eq!(initial_neutral.as_deref(), Some(long_ascii.as_str()));
        assert_eq!(utf8_os, expected_utf8);
        assert_eq!(utf8_neutral.as_deref(), Some(utf8_name.as_str()));
    }
}
