//! The drain worker's guest TLS, and which title context it belongs to.

use super::*;

#[cfg(all(windows, target_arch = "x86_64"))]
#[test]
fn the_drain_worker_has_a_guest_tls_swap_frame() {
    let _tlock = lock_and_reset_telemetry_for_test();
    let (ctx, temp_dir, file_ptr) = make_test_kernel_and_file("worker-tls", b"x");
    let _kguard = KernelContext::enter(&ctx);
    // An Xbox queue runs its batches on the drain worker; a Windows queue runs them inline.
    let queue_ptr = make_test_queue(QueueFlavor::Xbox);
    let seen = Arc::new(Mutex::new(None));
    let seen_by_signal = Arc::clone(&seen);
    let (fence_ptr, _log) = make_mock_fence(
        &MOCK_FENCE_VTBL,
        S_OK,
        Some(Box::new(move |_| {
            let framed = !crate::tls_bridge::win64::current_thread_swap_frame().is_null();
            let name = std::thread::current().name().map(str::to_owned);
            *seen_by_signal.lock().unwrap_or_else(|e| e.into_inner()) = Some((name, framed));
        })),
    );
    // SAFETY: live test objects.
    unsafe {
        queue_enqueue_signal(queue_ptr, fence_ptr, 1);
        queue_submit(queue_ptr);
        wait_queue_idle(queue_ptr);
        assert_eq!(queue_release(queue_ptr), 0);
        assert_eq!(mock_fence_release(fence_ptr), 0);
    }
    let (name, framed) = seen
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .take()
        .expect("the fence was signaled");
    let name = name.unwrap_or_default();
    assert!(name.starts_with("nyxia-dstorage-q-"), "signaled on {name}");
    assert!(
        framed,
        "a guest call from the worker would run on the host's TLS"
    );
    // SAFETY: the last reference to the test file object.
    assert_eq!(unsafe { file_release(file_ptr) }, 0);
    let _ = std::fs::remove_dir_all(&temp_dir);
}

/// Signal a mock fence from the drain worker of `queue_ptr`, under `ctx`, and wait for it.
///
/// # Safety
///
/// `queue_ptr` is a live Xbox test queue.
unsafe fn run_one_batch(queue_ptr: *mut c_void, ctx: &Arc<KernelContext>) {
    let _kguard = KernelContext::enter(ctx);
    let (fence_ptr, _log) = make_mock_fence(&MOCK_FENCE_VTBL, S_OK, None);
    // SAFETY: live test objects.
    unsafe {
        queue_enqueue_signal(queue_ptr, fence_ptr, 1);
        queue_submit(queue_ptr);
        wait_queue_idle(queue_ptr);
        assert_eq!(mock_fence_release(fence_ptr), 0);
    }
}

#[test]
fn the_drain_worker_leaves_one_context_before_it_joins_another() {
    use crate::kernel::worker_tls_probe::{fail_next_set_up, mark, sent_to};
    let _tlock = lock_and_reset_telemetry_for_test();
    let (first, first_dir, first_file) = make_test_kernel_and_file("worker-first", b"x");
    let (second, second_dir, second_file) = make_test_kernel_and_file("worker-second", b"x");
    let queue_ptr = make_test_queue(QueueFlavor::Xbox);
    let (first_at, second_at) = (Arc::as_ptr(&first), Arc::as_ptr(&second));
    let from = mark();

    // SAFETY: a live Xbox test queue.
    unsafe {
        run_one_batch(queue_ptr, &first);
        run_one_batch(queue_ptr, &first);
        assert_eq!(sent_to(from, first_at), [true]);

        // No attach is sent for a set-up that failed, and the next batch tries again.
        fail_next_set_up(second_at);
        run_one_batch(queue_ptr, &second);
        assert_eq!(sent_to(from, first_at), [true, false]);
        assert_eq!(sent_to(from, second_at), [false; 0]);
        run_one_batch(queue_ptr, &second);
        assert_eq!(sent_to(from, second_at), [true]);

        assert_eq!(queue_release(queue_ptr), 0);
    }
    assert_eq!(sent_to(from, first_at), [true, false]);
    assert_eq!(sent_to(from, second_at), [true, false]);
    // SAFETY: the last references to the test file objects.
    unsafe {
        assert_eq!(file_release(first_file), 0);
        assert_eq!(file_release(second_file), 0);
    }
    let _ = std::fs::remove_dir_all(&first_dir);
    let _ = std::fs::remove_dir_all(&second_dir);
}

#[test]
fn the_drain_worker_detaches_from_a_context_that_ends_with_its_batch() {
    use crate::kernel::worker_tls_probe::{mark, sent_to};
    use nyxia_os::test_wait::{BoundedGate, DEFAULT_TIMEOUT};

    let _tlock = lock_and_reset_telemetry_for_test();
    let (ctx, temp_dir, file_ptr) = make_test_kernel_and_file("worker-last", b"x");
    let queue_ptr = make_test_queue(QueueFlavor::Xbox);
    let started = BoundedGate::new();
    let go_on = BoundedGate::new();
    let _release_worker = go_on.release_guard();
    let started_cb = Arc::clone(&started);
    let go_on_cb = Arc::clone(&go_on);
    let (fence_ptr, _log) = make_mock_fence(
        &MOCK_FENCE_VTBL,
        S_OK,
        Some(Box::new(move |_| {
            started_cb.release();
            let _ = go_on_cb.wait_timeout(DEFAULT_TIMEOUT);
        })),
    );
    let context = Arc::downgrade(&ctx);
    let from = mark();
    // SAFETY: live test objects.
    unsafe {
        {
            let _kguard = KernelContext::enter(&ctx);
            queue_enqueue_signal(queue_ptr, fence_ptr, 1);
            queue_submit(queue_ptr);
        }
        started.wait("drain worker entered mock fence callback");
        // The test lets go while the batch runs: the worker holds the last reference.
        assert_eq!(file_release(file_ptr), 0);
        drop(ctx);
        go_on.release();
        wait_queue_idle(queue_ptr);
        assert_eq!(context.strong_count(), 0, "an idle worker holds no context");
        assert_eq!(sent_to(from, context.as_ptr()), [true, false]);
        assert_eq!(queue_release(queue_ptr), 0);
        assert_eq!(mock_fence_release(fence_ptr), 0);
    }
    let _ = std::fs::remove_dir_all(&temp_dir);
}
