//! Which page numbers are used when a list changes after `EnqueueRequest`.

use super::*;
use crate::kernel::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE};

const PAGE: usize = 64 * 1024;
const LEN: usize = 256;

/// Physical pages, each starting with a sentinel.
fn pages<const N: usize>() -> [usize; N] {
    let mut wanted = N as u64;
    let mut pfns = [0u64; N];
    // SAFETY: valid writable pointers for `N` pages.
    let ok = unsafe {
        crate::gamecore::win64_xmem_allocate_physical_pages(0, &mut wanted, pfns.as_mut_ptr())
    };
    assert_eq!(ok, 1);
    pfns.map(|pfn| {
        write_physical_pages(&[pfn], 0, &[0xCC; LEN]).unwrap();
        pfn as usize
    })
}

fn holds(pfn: usize, byte: u8) -> bool {
    holds_at(pfn, 0, byte)
}

fn holds_at(pfn: usize, offset: usize, byte: u8) -> bool {
    let mut got = [0u8; LEN];
    read_physical_pages(&[pfn as u64], offset, &mut got).unwrap();
    got == [byte; LEN]
}

fn request(list: *const usize, source: &[u8]) -> DStorageRequestXbox {
    DStorageRequestXbox {
        options: DStorageRequestOptionsXbox::new(1, false, 0, 0, true, false),
        destination: DStorageRequestDestinationXbox {
            pages: DStorageRequestDestinationPagesXbox {
                destination_page_array: list,
                destination_page_offset: 0,
            },
        },
        destination_size: source.len() as u32,
        source: DStorageRequestSourceXbox {
            source: source.as_ptr().cast::<c_void>(),
        },
        source_size: source.len() as u32,
        intermediate_size: 0,
        cancellation_tag: 0,
        name: std::ptr::null(),
    }
}

/// Store into a list the way the title does, through the address it gave to the queue.
fn set(list: *mut usize, index: usize, value: usize) {
    // SAFETY: the callers pass an index inside their live list.
    unsafe { std::ptr::write_volatile(list.add(index), value) }
}

fn finish(queue: *mut c_void, status: *mut c_void, slot: u32) {
    // SAFETY: live test queue and status array.
    unsafe {
        queue_enqueue_status(queue, status, slot);
        queue_submit(queue);
        wait_status_complete(status, slot);
        assert_eq!(status_get_hresult(status, slot), S_OK);
    }
}

fn counts() -> DStoragePageListCounts {
    super::super::page_lists::counts()
}

#[test]
fn a_list_that_is_usable_at_submit_replaces_the_copy() {
    let _lock = lock_and_reset_telemetry_for_test();
    let [old, new] = pages();
    let source = [1u8; LEN];
    let mut list = [old];
    let at = list.as_mut_ptr();
    let queue = make_test_queue(QueueFlavor::Xbox);
    let status = make_test_status_array(4);
    let before = counts();
    // SAFETY: live queue and request.
    unsafe { queue_enqueue_request_xbox(queue, &request(at, &source)) };
    set(at, 0, new);
    finish(queue, status, 0);
    assert!(holds(new, 1));
    assert!(holds(old, 0xCC));
    assert!(counts().since(&before).destination_replaced >= 1);
}

#[test]
fn a_list_that_is_not_usable_as_a_whole_leaves_the_whole_copy() {
    let _lock = lock_and_reset_telemetry_for_test();
    let [first, second, other] = pages();
    let source = vec![2u8; PAGE + LEN];
    let mut list = [first, second];
    let at = list.as_mut_ptr();
    let queue = make_test_queue(QueueFlavor::Xbox);
    let status = make_test_status_array(4);
    let before = counts();
    // SAFETY: live queue and request.
    unsafe { queue_enqueue_request_xbox(queue, &request(at, &source)) };
    // One usable number and one that is not, as in a stack array that has been reused.
    set(at, 0, other);
    set(at, 1, 0xCAFE_BAB0);
    finish(queue, status, 0);
    assert!(holds(first, 2));
    assert!(holds(second, 2));
    assert!(holds(other, 0xCC));
    assert!(counts().since(&before).destination_kept_copy >= 1);
}

#[test]
fn a_list_that_cannot_be_read_leaves_the_copy() {
    let _lock = lock_and_reset_telemetry_for_test();
    let (ctx, temp_dir, file) = make_test_kernel_and_file("page-list-gone", b"x");
    let _guard = KernelContext::enter(&ctx);
    let [page] = pages();
    let source = [3u8; LEN];
    let array = ctx.virtual_alloc(0, 4096, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    assert_ne!(array, 0);
    let at = array as *mut usize;
    set(at, 0, page);
    let queue = make_test_queue(QueueFlavor::Xbox);
    let status = make_test_status_array(4);
    let before = counts();
    // SAFETY: live queue and request.
    unsafe { queue_enqueue_request_xbox(queue, &request(at, &source)) };
    ctx.virtual_protect(array, 4096, PAGE_NOACCESS)
        .expect("protect the list");
    finish(queue, status, 0);
    assert!(holds(page, 3));
    assert!(counts().since(&before).destination_kept_copy >= 1);
    // SAFETY: the last reference to the test file object.
    assert_eq!(unsafe { file_release(file) }, 0);
    let _ = std::fs::remove_dir_all(&temp_dir);
}

#[test]
fn a_list_reused_after_submit_gives_each_request_its_own_pages() {
    let _lock = lock_and_reset_telemetry_for_test();
    let [a, b] = pages();
    let (first, second) = ([4u8; LEN], [5u8; LEN]);
    let mut list = [a];
    let at = list.as_mut_ptr();
    let queue = make_test_queue(QueueFlavor::Xbox);
    let status = make_test_status_array(4);
    // SAFETY: live queue and request.
    unsafe { queue_enqueue_request_xbox(queue, &request(at, &first)) };
    finish(queue, status, 0);
    set(at, 0, b);
    // SAFETY: live queue and request.
    unsafe { queue_enqueue_request_xbox(queue, &request(at, &second)) };
    finish(queue, status, 1);
    assert!(holds(a, 4));
    assert!(holds(b, 5));
}

#[test]
fn a_list_refilled_before_submit_gives_each_request_its_own_pages() {
    let _lock = lock_and_reset_telemetry_for_test();
    let [a, b, c] = pages();
    let sources = [[6u8; LEN], [7u8; LEN], [8u8; LEN]];
    let mut list = [0usize];
    let at = list.as_mut_ptr();
    let queue = make_test_queue(QueueFlavor::Xbox);
    let status = make_test_status_array(4);
    let before = counts();
    // One list, filled three times: only the last request may use what it holds at Submit.
    for (page, source) in [a, b, c].into_iter().zip(&sources) {
        set(at, 0, page);
        // SAFETY: live queue and request.
        unsafe { queue_enqueue_request_xbox(queue, &request(at, source)) };
    }
    finish(queue, status, 0);
    assert!(holds(a, 6));
    assert!(holds(b, 7));
    assert!(holds(c, 8));
    let counted = counts().since(&before);
    assert!(counted.shared >= 2);
    assert!(counted.destination_kept_copy >= 2);
}

#[test]
fn a_change_between_submit_and_the_write_is_not_followed() {
    let _lock = lock_and_reset_telemetry_for_test();
    let (ctx, temp_dir, file) = make_test_kernel_and_file("page-list-late", b"x");
    let _guard = KernelContext::enter(&ctx);
    let [taken, late] = pages();
    let source = [9u8; LEN];
    let array = ctx.virtual_alloc(0, 4096, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    assert_ne!(array, 0);
    set(array as *mut usize, 0, taken);
    let queue = make_test_queue(QueueFlavor::Xbox);
    let status = make_test_status_array(4);
    // A signal ahead of the request runs on the worker, after Submit and before the write.
    let (fence, _log) = make_mock_fence(
        &MOCK_FENCE_VTBL,
        S_OK,
        Some(Box::new(move |_| set(array as *mut usize, 0, late))),
    );
    // SAFETY: live test objects and request.
    unsafe {
        queue_enqueue_signal(queue, fence, 1);
        queue_enqueue_request_xbox(queue, &request(array as *const usize, &source));
    }
    finish(queue, status, 0);
    assert!(holds(taken, 9));
    assert!(holds(late, 0xCC));
    // SAFETY: the last references to the test objects.
    unsafe {
        assert_eq!(mock_fence_release(fence), 0);
        assert_eq!(file_release(file), 0);
    }
    let _ = std::fs::remove_dir_all(&temp_dir);
}

/// Enqueue one request per list, each from its own source byte, then submit them together.
fn write_lists(at: *mut usize, lists: &[(usize, &[usize])]) {
    let queue = make_test_queue(QueueFlavor::Xbox);
    let status = make_test_status_array(4);
    let sources: Vec<Vec<u8>> = (0u8..)
        .zip(lists)
        .map(|(i, (_, list))| vec![0x10 + i; (list.len() - 1) * PAGE + LEN])
        .collect();
    for ((start, list), source) in lists.iter().zip(&sources) {
        for (i, &page) in list.iter().enumerate() {
            set(at, start + i, page);
        }
        // SAFETY: live queue and request; `at` holds every list from its start.
        unsafe { queue_enqueue_request_xbox(queue, &request(at.add(*start), source)) };
    }
    finish(queue, status, 0);
}

#[test]
fn a_shorter_list_between_two_does_not_hide_the_refill() {
    let _lock = lock_and_reset_telemetry_for_test();
    let [same, first, last] = pages();
    let mut list = [0usize; 2];
    write_lists(
        list.as_mut_ptr(),
        &[(0, &[same, first]), (0, &[same]), (0, &[same, last])],
    );
    assert!(holds(first, 0x10));
    assert!(holds(last, 0x12));
}

#[test]
fn a_refill_after_an_equal_list_counts_for_both() {
    let _lock = lock_and_reset_telemetry_for_test();
    let [same, first, last] = pages();
    let mut list = [0usize; 2];
    write_lists(
        list.as_mut_ptr(),
        &[(0, &[same, first]), (0, &[same]), (0, &[last])],
    );
    // The second request wrote only the start of the page that the first one filled.
    assert!(holds(same, 0x11));
    assert!(holds_at(same, LEN, 0x10));
    assert!(holds(first, 0x10));
    assert!(holds(last, 0x12));
}

#[test]
fn a_refilled_list_does_not_replace_a_copy_that_cannot_be_used() {
    let _lock = lock_and_reset_telemetry_for_test();
    let [page] = pages();
    let (first, second) = ([1u8; 2 * LEN], [2u8; LEN]);
    let mut list = [0usize];
    let at = list.as_mut_ptr();
    let queue = make_test_queue(QueueFlavor::Xbox);
    let status = make_test_status_array(4);
    // SAFETY: live queue, status array and requests.
    unsafe {
        queue_enqueue_request_xbox(queue, &request(at, &first));
        set(at, 0, page);
        queue_enqueue_request_xbox(queue, &request(at, &second));
        queue_enqueue_status(queue, status, 0);
        queue_submit(queue);
        wait_status_complete(status, 0);
        assert_ne!(status_get_hresult(status, 0), S_OK);
    }
    assert!(!holds_at(page, LEN, 1), "the first request wrote the page");
}

#[test]
fn a_list_inside_another_counts_as_its_refill() {
    let _lock = lock_and_reset_telemetry_for_test();
    let [same, first, last] = pages();
    let mut list = [0usize; 2];
    write_lists(list.as_mut_ptr(), &[(0, &[same, first]), (1, &[last])]);
    assert!(holds(first, 0x10));
    assert!(holds(last, 0x11));
}

#[test]
fn a_list_freed_before_submit_leaves_the_copy() {
    let _lock = lock_and_reset_telemetry_for_test();
    let (ctx, temp_dir, file) = make_test_kernel_and_file("page-list-freed", b"x");
    let _guard = KernelContext::enter(&ctx);
    let [page] = pages();
    let source = [3u8; LEN];
    let array = ctx.virtual_alloc(0, 4096, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    assert_ne!(array, 0);
    set(array as *mut usize, 0, page);
    let queue = make_test_queue(QueueFlavor::Xbox);
    let status = make_test_status_array(4);
    // SAFETY: live queue and request.
    unsafe { queue_enqueue_request_xbox(queue, &request(array as *const usize, &source)) };
    assert!(ctx.virtual_free(array, 0, MEM_RELEASE));
    finish(queue, status, 0);
    assert!(holds(page, 3));
    // SAFETY: the last reference to the test file object.
    assert_eq!(unsafe { file_release(file) }, 0);
    let _ = std::fs::remove_dir_all(&temp_dir);
}
