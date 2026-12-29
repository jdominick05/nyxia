use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::time::Duration;

use nyxia_os::{
    ALLOCATION_GRANULARITY, AddressWaitTable, EventResetMode, GamepadState, HostAudio, HostEvent,
    HostGamepadPoller, HostInput, HostMutex, HostSemaphore, InputEvent, MemoryProtection,
    MultiWaitResult, OsError, RingBufferAudio, ThreadConfig, ThreadPriority, VirtualInput,
    WaitResult, Waitable, current_thread_name, default_clock, default_memory, default_page_watch,
    default_thread, merge_gamepad_with_keyboard, wait_multiple,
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
    let region_size = (page * 4)
        .div_ceil(ALLOCATION_GRANULARITY)
        .saturating_mul(ALLOCATION_GRANULARITY);
    let region = mem.reserve_watched(region_size, 0).unwrap();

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
        use std::sync::atomic::AtomicUsize;

        assert!(region.is_write_watched());
        mem.commit(&region, 0, page * 4, MemoryProtection::ReadWrite)
            .unwrap();

        let callback_hits = Arc::new(AtomicUsize::new(0));
        let hits_clone = Arc::clone(&callback_hits);
        match watch.register_watch(
            &region,
            Some(Arc::new(move |_addr| {
                hits_clone.fetch_add(1, Ordering::Relaxed);
            })),
        ) {
            Ok(handle) => {
                watch.reset_dirty_pages(&handle).unwrap();
                let page2 = region.base() + page * 2;
                let page3 = region.base() + page * 3;
                // SAFETY: pages 0..4 are committed ReadWrite inside `region`.
                unsafe {
                    *(page2 as *mut u8) = 0x7F;
                    *(page3 as *mut u8) = 0x3E;
                }

                // Partial take over [0..3*page) clears page 2 while leaving page 3 dirty.
                let partial = watch
                    .poll_dirty_pages_in_range(&handle, 0, page * 3, true)
                    .unwrap();
                assert_eq!(partial, vec![page2]);
                assert!(callback_hits.load(Ordering::Relaxed) >= 1);

                let remaining = watch.poll_dirty_pages(&handle, true).unwrap();
                assert_eq!(remaining, vec![page3]);

                let after_reset = watch.poll_dirty_pages(&handle, false).unwrap();
                assert!(after_reset.is_empty());

                watch.unregister_watch(handle).unwrap();
            }
            Err(OsError::Unsupported(reason)) => {
                eprintln!(
                    "skipping Linux PageWatch contract check in os_tests: kernel refused ({reason})"
                );
            }
            Err(other) => panic!("unexpected Linux PageWatch register_watch error: {other:?}"),
        }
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

#[test]
fn ring_buffer_audio_metrics_and_drain() {
    assert!(RingBufferAudio::new(0, 2, 16).is_err());
    assert!(RingBufferAudio::new(48_000, 0, 16).is_err());
    assert!(RingBufferAudio::new(48_000, 2, 0).is_err());

    let audio = RingBufferAudio::new(48_000, 2, 4).unwrap();
    assert_eq!(audio.sample_rate_hz(), 48_000);
    assert_eq!(audio.channels(), 2);
    assert_eq!(audio.capacity_samples(), 4);

    // Submit 6 samples into 4-sample ring: 4 accepted, 2 dropped.
    let accepted = audio
        .submit_pcm_f32(&[0.25, -0.25, 0.5, -0.5, 0.75, -0.75])
        .unwrap();
    assert_eq!(accepted, 4);

    let m1 = audio.metrics();
    assert_eq!(m1.submitted_samples, 6);
    assert_eq!(m1.dropped_samples, 2);
    assert_eq!(m1.buffered_samples, 4);

    // Drain 6 samples: 4 read, 2 zero-filled underrun.
    let mut out = [1.0f32; 6];
    let read = audio.drain_pcm_f32(&mut out);
    assert_eq!(read, 4);
    assert_eq!(out, [0.25, -0.25, 0.5, -0.5, 0.0, 0.0]);

    let m2 = audio.metrics();
    assert_eq!(m2.underrun_count, 1);
    assert_eq!(m2.underrun_samples, 2);
    assert_eq!(m2.buffered_samples, 0);

    audio.submit_pcm_f32(&[0.1, 0.2]).unwrap();
    audio.clear();
    assert_eq!(audio.metrics().buffered_samples, 0);
}

#[test]
fn virtual_input_gamepad_slots_and_event_queue() {
    let input = VirtualInput::new();
    assert!(input.gamepad_state(4).is_err());
    assert!(!input.gamepad_state(0).unwrap().connected);

    input
        .set_gamepad_state(
            0,
            GamepadState {
                connected: true,
                packet_number: 0,
                buttons: 0x1001,
                left_trigger: 128,
                right_trigger: 255,
                thumb_lx: -1234,
                thumb_ly: 4321,
                thumb_rx: 100,
                thumb_ry: -200,
            },
        )
        .unwrap();

    let pad0 = input.gamepad_state(0).unwrap();
    assert!(pad0.connected);
    assert_eq!(pad0.buttons, 0x1001);
    assert_eq!(pad0.left_trigger, 128);
    assert_eq!(pad0.right_trigger, 255);
    assert_eq!(pad0.thumb_lx, -1234);
    assert_eq!(pad0.thumb_ly, 4321);
    assert_eq!(pad0.packet_number, 1);

    input.push_event(InputEvent::Key {
        scancode: 0x1E,
        pressed: true,
    });
    let mut events = Vec::new();
    let count = input.poll_events(&mut events).unwrap();
    assert_eq!(count, 2);
    assert_eq!(input.pending_event_count(), 0);

    input.set_gamepad_connected(0, false).unwrap();
    let disconnected = input.gamepad_state(0).unwrap();
    assert!(!disconnected.connected);
    assert_eq!(disconnected.buttons, 0);
}

#[test]
fn host_mutex_recursion_ownership_and_timeout() {
    let mtx = Arc::new(HostMutex::new(true));
    assert!(mtx.is_owned());
    // Recursive acquisition on owning thread succeeds.
    assert_eq!(mtx.wait_timeout(Duration::ZERO), WaitResult::Signaled);

    let (tx, rx) = std::sync::mpsc::channel();
    let mtx_worker = Arc::clone(&mtx);
    let threads = default_thread();
    let t = threads
        .spawn(
            ThreadConfig::default(),
            Box::new(move || {
                // Owned by main thread -> times out and release fails.
                assert_eq!(
                    mtx_worker.wait_timeout(Duration::from_millis(10)),
                    WaitResult::TimedOut
                );
                assert!(mtx_worker.release().is_err());
                tx.send(()).unwrap();
                // Now wait for main thread to release both recursive holds.
                assert_eq!(
                    mtx_worker.wait_timeout(Duration::from_secs(2)),
                    WaitResult::Signaled
                );
                mtx_worker.release().unwrap();
            }),
        )
        .unwrap();

    rx.recv_timeout(Duration::from_secs(5))
        .expect("worker finished timeout and non-owner release checks");
    mtx.release().unwrap();
    assert!(mtx.is_owned());
    mtx.release().unwrap();
    t.join().unwrap();
    assert!(!mtx.is_owned());
}

#[test]
fn host_mutex_release_all_and_reacquire_count_depth_three_and_non_owner_error() {
    let mtx = Arc::new(HostMutex::new(false));
    let threads = default_thread();

    // Unowned mutex rejects `release_all`, and `reacquire_count(0)` is a safe no-op.
    assert!(mtx.release_all().is_err());
    mtx.reacquire_count(0);
    assert!(!mtx.is_owned());

    // Acquire to recursion depth 3 on the main thread.
    assert!(mtx.try_acquire());
    assert_eq!(mtx.wait(), WaitResult::Signaled);
    assert_eq!(mtx.wait_timeout(Duration::ZERO), WaitResult::Signaled);
    assert!(mtx.is_owned());

    // A non-owner thread cannot release_all or acquire while owned at depth 3.
    let mtx_check = Arc::clone(&mtx);
    let non_owner = threads
        .spawn(
            ThreadConfig::default(),
            Box::new(move || {
                assert!(mtx_check.release_all().is_err());
                assert!(!mtx_check.try_acquire());
            }),
        )
        .unwrap();
    non_owner.join().unwrap();

    // Spawn a thread blocked in `wait_multiple` to verify `release_all` notifies broadcasters.
    let mtx_waiter = Arc::clone(&mtx);
    let waiter = threads
        .spawn(
            ThreadConfig::default(),
            Box::new(move || {
                let objs = [Waitable::Mutex(&mtx_waiter)];
                let res = wait_multiple(&objs, false, Some(Duration::from_secs(2))).unwrap();
                assert_eq!(res, MultiWaitResult::Signaled(0));
                assert!(mtx_waiter.is_owned());
                std::thread::sleep(Duration::from_millis(15));
                assert_eq!(mtx_waiter.release_all().unwrap(), 1);
            }),
        )
        .unwrap();

    std::thread::sleep(Duration::from_millis(15));
    assert_eq!(mtx.release_all().unwrap(), 3);

    // Block in `reacquire_count(3)` until the waiter releases, then verify depth 3 was restored.
    waiter.join().unwrap();
    mtx.reacquire_count(3);
    assert!(mtx.is_owned());

    // Must release exactly 3 times before another thread can acquire.
    mtx.release().unwrap();
    assert!(mtx.is_owned());
    mtx.release().unwrap();
    assert!(mtx.is_owned());

    let mtx_probe = Arc::clone(&mtx);
    let still_owned = threads
        .spawn(
            ThreadConfig::default(),
            Box::new(move || {
                assert!(!mtx_probe.try_acquire());
            }),
        )
        .unwrap();
    still_owned.join().unwrap();

    mtx.release().unwrap();
    assert!(!mtx.is_owned());
    assert!(mtx.release().is_err());
}

#[test]
fn address_wait_table_wake_single_and_all() {
    let table = Arc::new(AddressWaitTable::new());
    let word = Arc::new(AtomicU32::new(7));
    let addr = Arc::as_ptr(&word).cast::<u8>() as usize;

    // Immediate return when value differs.
    let mismatch = 99u32.to_le_bytes();
    let res = unsafe {
        table.wait_on_address(addr as *const u8, &mismatch, Some(Duration::from_secs(1)))
    }
    .unwrap();
    assert_eq!(res, WaitResult::Signaled);

    // Timeout when value matches and nobody wakes.
    let expected = 7u32.to_le_bytes();
    let res = unsafe {
        table.wait_on_address(
            addr as *const u8,
            &expected,
            Some(Duration::from_millis(10)),
        )
    }
    .unwrap();
    assert_eq!(res, WaitResult::TimedOut);

    // Spawn two waiters, wake_all wakes both after value changes.
    let threads = default_thread();
    let mut handles = Vec::new();
    for _ in 0..2 {
        let t_ref = Arc::clone(&table);
        let w_ref = Arc::clone(&word);
        handles.push(
            threads
                .spawn(
                    ThreadConfig::default(),
                    Box::new(move || {
                        let ptr = Arc::as_ptr(&w_ref).cast::<u8>();
                        let cmp = 7u32.to_le_bytes();
                        let r = unsafe {
                            t_ref.wait_on_address(ptr, &cmp, Some(Duration::from_secs(2)))
                        }
                        .unwrap();
                        assert_eq!(r, WaitResult::Signaled);
                    }),
                )
                .unwrap(),
        );
    }

    std::thread::sleep(Duration::from_millis(20));
    word.store(8, Ordering::SeqCst);
    table.wake_all(addr);
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn wait_multiple_any_and_all_across_primitives_and_threads() {
    let ev = Arc::new(HostEvent::new(EventResetMode::Manual, false));
    let sem = Arc::new(HostSemaphore::new(0, 4).unwrap());
    let mtx = Arc::new(HostMutex::new(false));
    let stage2_gate = nyxia_os::test_wait::BoundedGate::new();
    let _release_stage2 = stage2_gate.release_guard();
    let threads = default_thread();

    let ev_w = Arc::clone(&ev);
    let sem_w = Arc::clone(&sem);
    let stage2_w = Arc::clone(&stage2_gate);
    let th = threads
        .spawn(
            ThreadConfig::default(),
            Box::new(move || {
                sem_w.release(1).unwrap();
                let _ = stage2_w.wait_timeout(nyxia_os::test_wait::DEFAULT_TIMEOUT);
                ev_w.set();
            }),
        )
        .unwrap();

    // wait_all = false wakes on first signaled object (sem at index 1); `ev` and `th`
    // stay unsignaled until `stage2_gate` opens, so index 1 wins deterministically.
    let objs_any = [
        Waitable::Event(&ev),
        Waitable::Semaphore(&sem),
        Waitable::Thread(&th),
    ];
    let res_any = wait_multiple(&objs_any, false, Some(Duration::from_secs(2))).unwrap();
    assert_eq!(res_any, MultiWaitResult::Signaled(1));
    stage2_gate.release();

    // Re-arm semaphore for wait_all = true across Event, Semaphore, Mutex, Thread.
    sem.release(1).unwrap();
    let objs_all = [
        Waitable::Event(&ev),
        Waitable::Semaphore(&sem),
        Waitable::Mutex(&mtx),
        Waitable::Thread(&th),
    ];
    let res_all = wait_multiple(&objs_all, true, Some(Duration::from_secs(2))).unwrap();
    assert_eq!(res_all, MultiWaitResult::Signaled(0));
    assert!(mtx.is_owned());
    mtx.release().unwrap();
    th.join().unwrap();
}

#[test]
fn host_gamepad_poller_lifecycle_and_poll_slots() {
    let poller = HostGamepadPoller::new();
    let slots = poller.poll_slots();
    assert_eq!(slots.len(), 4);
    for slot in slots {
        if !slot.connected {
            assert_eq!(slot, GamepadState::default());
        }
    }
    drop(poller);
}

#[test]
fn merge_gamepad_with_keyboard_preserves_hw_analogs_and_ors_buttons() {
    let hw = GamepadState {
        connected: true,
        packet_number: 42,
        buttons: 0x1000, // A
        left_trigger: 128,
        right_trigger: 255,
        thumb_lx: 12_345,
        thumb_ly: -23_456,
        thumb_rx: 500,
        thumb_ry: -500,
    };
    let kb = GamepadState {
        connected: true,
        packet_number: 1,
        buttons: 0x0100 | 0x0001, // LB + D-pad Up
        left_trigger: 10,
        right_trigger: 20,
        thumb_lx: 111,
        thumb_ly: 222,
        thumb_rx: 333,
        thumb_ry: 444,
    };
    let merged = merge_gamepad_with_keyboard(hw, kb);
    assert!(merged.connected);
    assert_eq!(merged.packet_number, 42);
    assert_eq!(merged.buttons, 0x1101);
    assert_eq!(merged.left_trigger, 128);
    assert_eq!(merged.right_trigger, 255);
    assert_eq!(merged.thumb_lx, 12_345);
    assert_eq!(merged.thumb_ly, -23_456);
    assert_eq!(merged.thumb_rx, 500);
    assert_eq!(merged.thumb_ry, -500);

    // When hw is disconnected, kb provides connected state, buttons, and analogs.
    let disconnected_hw = GamepadState::default();
    let kb_only = merge_gamepad_with_keyboard(disconnected_hw, kb);
    assert_eq!(kb_only, kb);

    // When hw is connected but idle (zero sticks/triggers), kb analogs flow through.
    let idle_hw = GamepadState {
        connected: true,
        packet_number: 99,
        buttons: 0x0010, // Start
        ..GamepadState::default()
    };
    let active_kb = GamepadState {
        connected: true,
        packet_number: 7,
        buttons: 0x2000, // B
        left_trigger: 255,
        right_trigger: 120,
        thumb_lx: 32_767,
        thumb_ly: -32_767,
        thumb_rx: -32_767,
        thumb_ry: 32_767,
    };
    let merged_idle = merge_gamepad_with_keyboard(idle_hw, active_kb);
    assert!(merged_idle.connected);
    assert_eq!(merged_idle.packet_number, 99);
    assert_eq!(merged_idle.buttons, 0x2010);
    assert_eq!(merged_idle.left_trigger, 255);
    assert_eq!(merged_idle.right_trigger, 120);
    assert_eq!(merged_idle.thumb_lx, 32_767);
    assert_eq!(merged_idle.thumb_ly, -32_767);
    assert_eq!(merged_idle.thumb_rx, -32_767);
    assert_eq!(merged_idle.thumb_ry, 32_767);

    // Per-channel magnitude selection handles i16::MIN without overflow and prefers hw on ties.
    let extreme_hw = GamepadState {
        connected: true,
        packet_number: 100,
        left_trigger: 64,
        right_trigger: 200,
        thumb_lx: i16::MIN, // |i16::MIN| = 32768 > 32767
        thumb_ly: 1_000,    // smaller than kb
        thumb_rx: -32_767,  // tie with kb magnitude
        thumb_ry: 500,      // smaller than |i16::MIN|
        ..GamepadState::default()
    };
    let extreme_kb = GamepadState {
        connected: true,
        packet_number: 2,
        left_trigger: 255,
        right_trigger: 100,
        thumb_lx: 32_767,
        thumb_ly: -32_767,
        thumb_rx: 32_767,
        thumb_ry: i16::MIN,
        ..GamepadState::default()
    };
    let merged_extreme = merge_gamepad_with_keyboard(extreme_hw, extreme_kb);
    assert_eq!(merged_extreme.left_trigger, 255);
    assert_eq!(merged_extreme.right_trigger, 200);
    assert_eq!(merged_extreme.thumb_lx, i16::MIN);
    assert_eq!(merged_extreme.thumb_ly, -32_767);
    assert_eq!(merged_extreme.thumb_rx, -32_767);
    assert_eq!(merged_extreme.thumb_ry, i16::MIN);
}

#[test]
fn test_wait_barrier_reuses_rounds_times_out_and_aborts_on_drop() {
    use nyxia_os::test_wait::{BoundedBarrier, BoundedGate, DEFAULT_TIMEOUT, WaitTimeout};

    // Two-party reusable barrier passes two consecutive rounds.
    let barrier = BoundedBarrier::new(2);
    let peer = {
        let barrier = Arc::clone(&barrier);
        std::thread::spawn(move || {
            barrier.wait("round 1");
            barrier.wait("round 2");
        })
    };
    barrier.wait("round 1");
    barrier.wait("round 2");
    peer.join().unwrap();

    // Missing peer times out and marks the barrier aborted for later callers.
    let solo = BoundedBarrier::new(2);
    assert_eq!(
        solo.wait_timeout(Duration::from_millis(10)),
        Err(WaitTimeout::TimedOut)
    );
    assert_eq!(
        solo.wait_timeout(DEFAULT_TIMEOUT),
        Err(WaitTimeout::Aborted)
    );

    // Dropping an abort guard immediately unblocks a waiting peer.
    let aborted = BoundedBarrier::new(2);
    let guard = aborted.abort_guard();
    let entered = BoundedGate::new();
    let waiter = {
        let aborted = Arc::clone(&aborted);
        let entered = Arc::clone(&entered);
        std::thread::spawn(move || {
            entered.release();
            aborted.wait_timeout(DEFAULT_TIMEOUT)
        })
    };
    entered.wait("abort waiter started");
    drop(guard);
    assert_eq!(waiter.join().unwrap(), Err(WaitTimeout::Aborted));
}

#[test]
fn test_wait_gate_and_wait_until_respect_bounds_and_drop_guards() {
    use nyxia_os::test_wait::{BoundedGate, DEFAULT_TIMEOUT, recv_timeout, wait_until};

    let gate = BoundedGate::new();
    assert!(!gate.is_released());
    assert!(!gate.wait_timeout(Duration::from_millis(10)));

    let guard = gate.release_guard();
    drop(guard);
    assert!(gate.is_released());
    assert!(gate.wait_timeout(Duration::ZERO));

    let (tx, rx) = std::sync::mpsc::channel();
    tx.send(42u32).unwrap();
    assert_eq!(recv_timeout(&rx, DEFAULT_TIMEOUT, "channel message"), 42);

    let flag = std::sync::atomic::AtomicBool::new(false);
    let mut polls = 0u32;
    wait_until(DEFAULT_TIMEOUT, "poll flips flag", || {
        polls += 1;
        if polls >= 3 {
            flag.store(true, Ordering::Release);
        }
        flag.load(Ordering::Acquire)
    });
    assert!(flag.load(Ordering::Acquire));
}
