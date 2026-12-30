//! Which page numbers are used when a list changes after `EnqueueRequest`.

use super::*;
use crate::kernel::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE};

const PAGE: usize = 64 * 1024;
const LEN: usize = 256;

/// Releases test queues, status arrays, physical pages and other handles on exit, also on unwind.
#[derive(Default)]
struct Cleanup {
    queues: Vec<*mut c_void>,
    statuses: Vec<*mut c_void>,
    pages: Vec<u64>,
    fences: Vec<*mut c_void>,
    files: Vec<*mut c_void>,
    dirs: Vec<std::path::PathBuf>,
}

impl Cleanup {
    fn queue(&mut self) -> *mut c_void {
        let queue = make_test_queue(QueueFlavor::Xbox);
        self.queues.push(queue);
        queue
    }

    fn status(&mut self) -> *mut c_void {
        let status = make_test_status_array(4);
        self.statuses.push(status);
        status
    }

    /// Physical pages, each starting with a sentinel.
    fn pages<const N: usize>(&mut self) -> [usize; N] {
        let mut wanted = N as u64;
        let mut pfns = [0u64; N];
        // SAFETY: valid writable pointers for `N` pages.
        let ok = unsafe {
            crate::gamecore::win64_xmem_allocate_physical_pages(0, &mut wanted, pfns.as_mut_ptr())
        };
        assert_eq!(ok, 1);
        self.pages.extend_from_slice(&pfns);
        pfns.map(|pfn| {
            write_physical_pages(&[pfn], 0, &[0xCC; LEN]).unwrap();
            pfn as usize
        })
    }

    fn fence(&mut self, fence: *mut c_void) {
        self.fences.push(fence);
    }

    fn file(&mut self, file: *mut c_void) {
        self.files.push(file);
    }

    fn dir(&mut self, dir: std::path::PathBuf) {
        self.dirs.push(dir);
    }
}

impl Drop for Cleanup {
    fn drop(&mut self) {
        let mut problem: Option<&'static str> = None;
        // Release queues first so every drain worker joins before status arrays, pages, fences,
        // files or temp directories are torn down.
        for queue in self.queues.drain(..) {
            // SAFETY: owned test queue created by `make_test_queue`.
            if unsafe { queue_release(queue) } != 0 {
                problem.get_or_insert("test queue still referenced on drop");
            }
        }
        for status in self.statuses.drain(..) {
            // SAFETY: owned test status array created by `make_test_status_array`.
            if unsafe { status_release(status) } != 0 {
                problem.get_or_insert("test status array still referenced on drop");
            }
        }
        if !self.pages.is_empty() {
            // SAFETY: live PFNs allocated by `win64_xmem_allocate_physical_pages`.
            let ok = unsafe {
                crate::gamecore::win64_xmem_free_physical_pages(
                    self.pages.len(),
                    self.pages.as_ptr(),
                )
            };
            if ok != 1 {
                problem.get_or_insert("test physical pages failed to free");
            }
            self.pages.clear();
        }
        for fence in self.fences.drain(..) {
            // SAFETY: owned test mock fence created by `make_mock_fence`.
            if unsafe { mock_fence_release(fence) } != 0 {
                problem.get_or_insert("test mock fence still referenced on drop");
            }
        }
        for file in self.files.drain(..) {
            // SAFETY: owned test file created by `make_test_kernel_and_file`.
            if unsafe { file_release(file) } != 0 {
                problem.get_or_insert("test file still referenced on drop");
            }
        }
        for dir in self.dirs.drain(..) {
            let _ = std::fs::remove_dir_all(dir);
        }
        if !std::thread::panicking()
            && let Some(msg) = problem
        {
            panic!("{msg}");
        }
    }
}

fn holds(pfn: usize, byte: u8) -> bool {
    holds_at(pfn, 0, byte)
}

fn holds_at(pfn: usize, offset: usize, byte: u8) -> bool {
    let mut got = [0u8; LEN];
    read_physical_pages(&[pfn as u64], offset, &mut got).unwrap();
    got == [byte; LEN]
}

fn request_sized(list: *const usize, dst_size: usize, source: &[u8]) -> DStorageRequestXbox {
    DStorageRequestXbox {
        options: DStorageRequestOptionsXbox::new(1, false, 0, 0, true, false),
        destination: DStorageRequestDestinationXbox {
            pages: DStorageRequestDestinationPagesXbox {
                destination_page_array: list,
                destination_page_offset: 0,
            },
        },
        destination_size: dst_size as u32,
        source: DStorageRequestSourceXbox {
            source: source.as_ptr().cast::<c_void>(),
        },
        source_size: source.len() as u32,
        intermediate_size: 0,
        cancellation_tag: 0,
        name: std::ptr::null(),
    }
}

fn request(list: *const usize, source: &[u8]) -> DStorageRequestXbox {
    request_sized(list, source.len(), source)
}

fn queued_request(req: DStorageRequestXbox, dst_pages: Vec<u64>) -> QueuedRequestXbox {
    QueuedRequestXbox {
        req,
        dst_pages: Some(dst_pages),
        dst_page_offset: 0,
        src_pages: None,
        src_page_offset: 0,
        enqueue_error: None,
        bcpack_tables: None,
        pages_refreshed: false,
        _file_ref: None,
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
    let source = [1u8; LEN];
    let mut own = Cleanup::default();
    let [old, new] = own.pages();
    let mut list = [old];
    let at = list.as_mut_ptr();
    let queue = own.queue();
    let status = own.status();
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
    let source = vec![2u8; PAGE + LEN];
    let mut own = Cleanup::default();
    let [first, second, other] = own.pages();
    let mut list = [first, second];
    let at = list.as_mut_ptr();
    let queue = own.queue();
    let status = own.status();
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
    let _kguard = KernelContext::enter(&ctx);
    let source = [3u8; LEN];
    let mut own = Cleanup::default();
    own.file(file);
    own.dir(temp_dir);
    let [page] = own.pages();
    let array = ctx.virtual_alloc(0, 4096, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    assert_ne!(array, 0);
    let at = array as *mut usize;
    set(at, 0, page);
    let queue = own.queue();
    let status = own.status();
    let before = counts();
    // SAFETY: live queue and request.
    unsafe { queue_enqueue_request_xbox(queue, &request(at, &source)) };
    ctx.virtual_protect(array, 4096, PAGE_NOACCESS)
        .expect("protect the list");
    finish(queue, status, 0);
    assert!(holds(page, 3));
    assert!(counts().since(&before).destination_kept_copy >= 1);
}

#[test]
fn a_list_reused_after_submit_gives_each_request_its_own_pages() {
    let _lock = lock_and_reset_telemetry_for_test();
    let (first, second) = ([4u8; LEN], [5u8; LEN]);
    let mut own = Cleanup::default();
    let [a, b] = own.pages();
    let mut list = [a];
    let at = list.as_mut_ptr();
    let queue = own.queue();
    let status = own.status();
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
    let sources = [[6u8; LEN], [7u8; LEN], [8u8; LEN]];
    let mut own = Cleanup::default();
    let [a, b, c] = own.pages();
    let mut list = [0usize];
    let at = list.as_mut_ptr();
    let queue = own.queue();
    let status = own.status();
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
    let _kguard = KernelContext::enter(&ctx);
    let source = [9u8; LEN];
    let mut own = Cleanup::default();
    own.file(file);
    own.dir(temp_dir);
    let [taken, late] = own.pages();
    let array = ctx.virtual_alloc(0, 4096, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    assert_ne!(array, 0);
    set(array as *mut usize, 0, taken);
    let queue = own.queue();
    let status = own.status();
    // A signal ahead of the request runs on the worker, after Submit and before the write.
    let (fence, _log) = make_mock_fence(
        &MOCK_FENCE_VTBL,
        S_OK,
        Some(Box::new(move |_| set(array as *mut usize, 0, late))),
    );
    own.fence(fence);
    // SAFETY: live test objects and request.
    unsafe {
        queue_enqueue_signal(queue, fence, 1);
        queue_enqueue_request_xbox(queue, &request(array as *const usize, &source));
    }
    finish(queue, status, 0);
    assert!(holds(taken, 9));
    assert!(holds(late, 0xCC));
}

/// Enqueue one request per list, each from its own source byte, then submit them together.
fn write_lists(at: *mut usize, lists: &[(usize, &[usize])]) {
    let sources: Vec<Vec<u8>> = (0u8..)
        .zip(lists)
        .map(|(i, (_, list))| vec![0x10 + i; (list.len() - 1) * PAGE + LEN])
        .collect();
    let mut own = Cleanup::default();
    let queue = own.queue();
    let status = own.status();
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
    let mut own = Cleanup::default();
    let [same, first, last] = own.pages();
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
    let mut own = Cleanup::default();
    let [same, first, last] = own.pages();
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
    let (first, second) = ([1u8; 2 * LEN], [2u8; LEN]);
    let mut own = Cleanup::default();
    let [page] = own.pages();
    let mut list = [0usize];
    let at = list.as_mut_ptr();
    let queue = own.queue();
    let status = own.status();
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
    let mut own = Cleanup::default();
    let [same, first, last] = own.pages();
    let mut list = [0usize; 2];
    write_lists(list.as_mut_ptr(), &[(0, &[same, first]), (1, &[last])]);
    assert!(holds(first, 0x10));
    assert!(holds(last, 0x11));
}

#[test]
fn a_list_freed_before_submit_leaves_the_copy() {
    let _lock = lock_and_reset_telemetry_for_test();
    let (ctx, temp_dir, file) = make_test_kernel_and_file("page-list-freed", b"x");
    let _kguard = KernelContext::enter(&ctx);
    let source = [3u8; LEN];
    let mut own = Cleanup::default();
    own.file(file);
    own.dir(temp_dir);
    let [page] = own.pages();
    let array = ctx.virtual_alloc(0, 4096, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    assert_ne!(array, 0);
    set(array as *mut usize, 0, page);
    let queue = own.queue();
    let status = own.status();
    // SAFETY: live queue and request.
    unsafe { queue_enqueue_request_xbox(queue, &request(array as *const usize, &source)) };
    assert!(ctx.virtual_free(array, 0, MEM_RELEASE));
    finish(queue, status, 0);
    assert!(holds(page, 3));
}

#[test]
fn a_skipped_untracked_read_does_not_count_as_kept_copy() {
    let _lock = lock_and_reset_telemetry_for_test();
    let (ctx, temp_dir, file) = make_test_kernel_and_file("page-list-skipped", b"x");
    let _kguard = KernelContext::enter(&ctx);
    let source = [1u8; LEN];
    let mut own = Cleanup::default();
    own.file(file);
    own.dir(temp_dir);
    let [old, new] = own.pages();

    // Untracked list with a usable enqueue copy: skipped when the OS is not asked about untracked
    // memory, so the copy stays without incrementing `kept_copy`.
    let mut list = [old];
    let at = list.as_mut_ptr();
    set(at, 0, new);
    let mut skipped = queued_request(request(at, &source), vec![old as u64]);
    let before = counts();
    super::super::page_lists::take_for_request_without_untracked_check(&mut skipped);
    assert_eq!(skipped.dst_pages, Some(vec![old as u64]));
    assert_eq!(counts().since(&before), DStoragePageListCounts::default());

    // When the enqueue copy is unusable, the untracked list is still read so a list filled after
    // enqueue takes effect.
    let mut filled = queued_request(request(at, &source), vec![0]);
    let before = counts();
    super::super::page_lists::take_for_request_without_untracked_check(&mut filled);
    assert_eq!(filled.dst_pages, Some(vec![new as u64]));
    assert_eq!(counts().since(&before), DStoragePageListCounts::default());

    // A tracked but unreadable list still counts as `kept_copy` on the same path.
    let array = ctx.virtual_alloc(0, 4096, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    assert_ne!(array, 0);
    set(array as *mut usize, 0, old);
    ctx.virtual_protect(array, 4096, PAGE_NOACCESS)
        .expect("protect the list");
    let mut unreadable = queued_request(request(array as *const usize, &source), vec![old as u64]);
    let before = counts();
    super::super::page_lists::take_for_request_without_untracked_check(&mut unreadable);
    assert_eq!(unreadable.dst_pages, Some(vec![old as u64]));
    assert_eq!(counts().since(&before).destination_kept_copy, 1);
}

#[test]
fn a_later_request_on_an_untouched_entry_does_not_mark_a_list_shared() {
    let _lock = lock_and_reset_telemetry_for_test();
    let (first, second) = ([0x21u8; LEN], [0x22u8; LEN]);
    let mut own = Cleanup::default();
    let [old, tail, later_page, updated] = own.pages();
    let mut list = [old, tail];
    let at = list.as_mut_ptr();
    let queue = own.queue();
    let status = own.status();
    let before = counts();
    // SAFETY: live queue and requests; `list` has 2 entries covering `2 * PAGE`.
    unsafe {
        // `destination_size` spans two pages, while `source_size` touches only entry 0.
        queue_enqueue_request_xbox(queue, &request_sized(at, 2 * PAGE, &first));
        // A later request in the same Submit refills untouched entry 1 while the caller also
        // updates entry 0 for the first request before Submit.
        set(at, 1, later_page);
        queue_enqueue_request_xbox(queue, &request(at.add(1), &second));
        set(at, 0, updated);
    }
    finish(queue, status, 0);
    assert!(holds(updated, 0x21));
    assert!(holds(old, 0xCC));
    assert!(holds(tail, 0xCC));
    assert!(holds(later_page, 0x22));
    let counted = counts().since(&before);
    assert_eq!(counted.shared, 0);
    assert_eq!(counted.destination_kept_copy, 0);
    assert_eq!(counted.destination_replaced, 1);
}

#[test]
fn a_change_in_an_untouched_entry_does_not_count_as_replaced() {
    let _lock = lock_and_reset_telemetry_for_test();
    let sources = [[0x31u8; LEN], [0x32u8; LEN]];
    let source = [0x33u8; LEN];
    let mut own = Cleanup::default();
    let [touched, tail, other, updated] = own.pages();
    let queue = own.queue();
    let status = own.status();

    // Untouched entry 1 changes to another valid PFN, then to 0, while touched entry 0 stays.
    for ((slot, source), replacement) in sources.iter().enumerate().zip([other, 0usize]) {
        let mut list = [touched, tail];
        let at = list.as_mut_ptr();
        let before = counts();
        // SAFETY: live queue and request; `list` has 2 entries covering `2 * PAGE`.
        unsafe { queue_enqueue_request_xbox(queue, &request_sized(at, 2 * PAGE, source)) };
        set(at, 1, replacement);
        finish(queue, status, slot as u32);
        assert!(holds(touched, source[0]));
        assert!(holds(tail, 0xCC));
        assert!(holds(other, 0xCC));
        assert_eq!(counts().since(&before), DStoragePageListCounts::default());
    }

    // Replacing a touched entry keeps the copy's full `byte_len` length for failure reports.
    let list = [updated, 0usize];
    let mut queued = queued_request(
        request_sized(list.as_ptr(), 2 * PAGE, &source),
        vec![touched as u64, tail as u64],
    );
    let before = counts();
    super::super::page_lists::take_for_request(&mut queued);
    assert_eq!(queued.dst_pages, Some(vec![updated as u64, 0]));
    assert_eq!(counts().since(&before).destination_replaced, 1);
}

#[test]
fn the_test_guard_releases_resources_when_an_assertion_fails() {
    let _lock = lock_and_reset_telemetry_for_test();
    let (fence, fence_log) = make_mock_fence(&MOCK_FENCE_VTBL, S_OK, None);
    let mut pfn = 0u64;
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut own = Cleanup::default();
        own.fence(fence);
        let [page] = own.pages();
        pfn = page as u64;
        let queue = own.queue();
        let status = own.status();
        finish(queue, status, 0);
        // Leave pending ops holding extra refs on `fence` and `status` so `fence_log.dropped`
        // becomes true only if `Cleanup::drop` drains and releases the queue as well as the fence.
        // SAFETY: live test queue, status array and mock fence.
        unsafe {
            queue_enqueue_signal(queue, fence, 1);
            queue_enqueue_status(queue, status, 1);
        }
        panic!("simulated assertion failure");
    }));
    assert!(result.is_err());
    assert!(
        fence_log.dropped.load(Ordering::Acquire),
        "queue or fence was not released on unwind"
    );
    assert_eq!(
        crate::gamecore::validate_physical_pages(&[pfn], 0, LEN),
        Err(PhysicalPageIoError::InvalidPfn(pfn)),
        "physical page was not freed on unwind"
    );
}
