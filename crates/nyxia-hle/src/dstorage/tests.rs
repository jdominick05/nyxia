use super::*;

mod page_lists;
mod unpack_aside;
mod worker_tls;
mod write_notify;

fn dummy_mem_req(
    opts: DStorageRequestOptionsXbox,
    dst_ptr: *mut c_void,
    dst_size: u32,
    src_ptr: *const c_void,
    src_size: u32,
) -> QueuedRequestXbox {
    QueuedRequestXbox {
        req: DStorageRequestXbox {
            options: opts,
            destination: DStorageRequestDestinationXbox {
                destination: dst_ptr,
            },
            destination_size: dst_size,
            source: DStorageRequestSourceXbox { source: src_ptr },
            source_size: src_size,
            intermediate_size: 0,
            cancellation_tag: 0,
            name: std::ptr::null(),
        },
        dst_pages: None,
        dst_page_offset: 0,
        src_pages: None,
        src_page_offset: 0,
        enqueue_error: None,
        bcpack_tables: None,
        pages_refreshed: false,
        _file_ref: None,
    }
}

fn wait_status_complete(status: *mut c_void, index: u32) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    // SAFETY: `status` is a live `DStorageStatusArrayObject`.
    while !unsafe { status_is_complete(status, index) } {
        assert!(
            std::time::Instant::now() < deadline,
            "timed out waiting for DirectStorage status slot {index}"
        );
        std::thread::yield_now();
    }
}

fn wait_queue_idle(queue: *mut c_void) {
    assert!(!queue.is_null());
    // SAFETY: `queue` is a live `DStorageQueueObject`.
    let obj = unsafe { &*(queue as *const DStorageQueueObject) };
    obj.wait_idle();
}

#[test]
fn execute_request_xbox_classifies_failures_and_preserves_hresults() {
    let _tlock = lock_and_reset_telemetry_for_test();
    let src = [0x11u8; 64];
    let mut dst = [0u8; 64];
    let mut scratch = DStorageScratch::default();

    // Combined BCPack + swizzle fails closed with E_INVALIDARG.
    let mut bcpack_swizzle = dummy_mem_req(
        DStorageRequestOptionsXbox::new(1, false, 3, 2, false, false),
        dst.as_mut_ptr() as *mut c_void,
        dst.len() as u32,
        src.as_ptr() as *const c_void,
        src.len() as u32,
    );
    assert_eq!(
        execute_request_xbox(&mut bcpack_swizzle, &mut scratch),
        DStorageRequestResult::err(E_INVALIDARG, "bcpack_combined_unsupported", 3)
    );

    // Missing BCPack runtime tables fail closed with E_NOTIMPL.
    let mut bcpack_missing = dummy_mem_req(
        DStorageRequestOptionsXbox::new(1, false, 3, 0, false, false),
        dst.as_mut_ptr() as *mut c_void,
        dst.len() as u32,
        src.as_ptr() as *const c_void,
        src.len() as u32,
    );
    assert_eq!(
        execute_request_xbox(&mut bcpack_missing, &mut scratch),
        DStorageRequestResult::err(E_NOTIMPL, "bcpack_missing_tables", 3)
    );

    // Swizzle unsupported.
    let mut swizzle = dummy_mem_req(
        DStorageRequestOptionsXbox::new(1, false, 0, 7, false, false),
        dst.as_mut_ptr() as *mut c_void,
        dst.len() as u32,
        src.as_ptr() as *const c_void,
        src.len() as u32,
    );
    assert_eq!(
        execute_request_xbox(&mut swizzle, &mut scratch),
        DStorageRequestResult::err(E_NOTIMPL, "swizzle_unsupported", 7)
    );

    // Enqueue snapshot validation tags.
    assert_eq!(
        snapshot_page_array(std::ptr::null(), 0, 64).unwrap_err(),
        DStorageRequestResult::err(E_POINTER, "enqueue_null_page_array", 0)
    );
    assert_eq!(
        snapshot_page_array(
            std::ptr::dangling::<usize>(),
            0,
            MAX_DSTORAGE_REQUEST_BYTES + 1
        )
        .unwrap_err(),
        DStorageRequestResult::err(
            E_INVALIDARG,
            "enqueue_size_too_large",
            (MAX_DSTORAGE_REQUEST_BYTES + 1) as u64,
        )
    );
    assert_eq!(
        map_physical_io_error(PhysicalPageIoError::InvalidPfn(0xDEAD_BEE0), true),
        DStorageRequestResult::err(E_INVALIDARG, "dst_invalid_pfn", 0xDEAD_BEE0)
    );
    assert_eq!(
        map_physical_io_error(PhysicalPageIoError::InvalidPfn(0xCAFE_BAB0), false),
        DStorageRequestResult::err(E_INVALIDARG, "src_invalid_pfn", 0xCAFE_BAB0)
    );
    assert_eq!(
        map_physical_io_error(PhysicalPageIoError::OutOfBounds, true),
        DStorageRequestResult::err(E_INVALIDARG, "dst_out_of_bounds", 0)
    );
    assert_eq!(
        map_physical_io_error(PhysicalPageIoError::OutOfBounds, false),
        DStorageRequestResult::err(E_INVALIDARG, "src_out_of_bounds", 0)
    );
    assert_eq!(
        map_physical_io_error(PhysicalPageIoError::AllocationFailed, true),
        DStorageRequestResult::err(E_FAIL, "dst_alloc_failed", 0)
    );
    assert_eq!(
        map_physical_io_error(PhysicalPageIoError::AllocationFailed, false),
        DStorageRequestResult::err(E_FAIL, "src_alloc_failed", 0)
    );

    // Size & pointer checks.
    let mut too_large = dummy_mem_req(
        DStorageRequestOptionsXbox::new(1, false, 0, 0, false, false),
        dst.as_mut_ptr() as *mut c_void,
        (MAX_DSTORAGE_REQUEST_BYTES + 1) as u32,
        src.as_ptr() as *const c_void,
        16,
    );
    assert_eq!(
        execute_request_xbox(&mut too_large, &mut scratch),
        DStorageRequestResult::err(
            E_INVALIDARG,
            "size_too_large",
            (MAX_DSTORAGE_REQUEST_BYTES + 1) as u64,
        )
    );

    let mut zero_dst = dummy_mem_req(
        DStorageRequestOptionsXbox::new(1, false, 0, 0, false, false),
        dst.as_mut_ptr() as *mut c_void,
        0,
        src.as_ptr() as *const c_void,
        12,
    );
    assert_eq!(
        execute_request_xbox(&mut zero_dst, &mut scratch),
        DStorageRequestResult::err(E_INVALIDARG, "zero_dst_nonzero_src", 12)
    );

    let mut src_gt_dst = dummy_mem_req(
        DStorageRequestOptionsXbox::new(1, false, 0, 0, false, false),
        dst.as_mut_ptr() as *mut c_void,
        8,
        src.as_ptr() as *const c_void,
        16,
    );
    assert_eq!(
        execute_request_xbox(&mut src_gt_dst, &mut scratch),
        DStorageRequestResult::err(E_INVALIDARG, "src_gt_dst", 16)
    );

    let mut null_dst = dummy_mem_req(
        DStorageRequestOptionsXbox::new(1, false, 0, 0, false, false),
        std::ptr::null_mut(),
        16,
        src.as_ptr() as *const c_void,
        16,
    );
    assert_eq!(
        execute_request_xbox(&mut null_dst, &mut scratch),
        DStorageRequestResult::err(E_POINTER, "null_dst_ptr", 0)
    );

    let mut null_src = dummy_mem_req(
        DStorageRequestOptionsXbox::new(1, false, 0, 0, false, false),
        dst.as_mut_ptr() as *mut c_void,
        16,
        std::ptr::null(),
        16,
    );
    assert_eq!(
        execute_request_xbox(&mut null_src, &mut scratch),
        DStorageRequestResult::err(E_POINTER, "null_src_ptr", 16)
    );

    // Corrupt zlib stream.
    let mut bad_zlib = dummy_mem_req(
        DStorageRequestOptionsXbox::new(1, true, 0, 0, false, false),
        dst.as_mut_ptr() as *mut c_void,
        dst.len() as u32,
        src.as_ptr() as *const c_void,
        16,
    );
    assert_eq!(
        execute_request_xbox(&mut bad_zlib, &mut scratch),
        DStorageRequestResult::err(E_FAIL, "zlib_decompress_failed", 16)
    );

    // Physical destination invalid PFN (reports exact bad PFN) and out-of-bounds.
    let mut bad_dst_pfn = QueuedRequestXbox {
        req: DStorageRequestXbox {
            options: DStorageRequestOptionsXbox::new(1, false, 0, 0, true, false),
            destination: DStorageRequestDestinationXbox {
                pages: DStorageRequestDestinationPagesXbox {
                    destination_page_array: std::ptr::null(),
                    destination_page_offset: 0,
                },
            },
            destination_size: 64,
            source: DStorageRequestSourceXbox {
                source: src.as_ptr() as *const c_void,
            },
            source_size: 64,
            intermediate_size: 0,
            cancellation_tag: 0,
            name: std::ptr::null(),
        },
        dst_pages: Some(vec![0xBAD0_0010]),
        dst_page_offset: 0,
        src_pages: None,
        src_page_offset: 0,
        enqueue_error: None,
        bcpack_tables: None,
        pages_refreshed: false,
        _file_ref: None,
    };
    assert_eq!(
        execute_request_xbox(&mut bad_dst_pfn, &mut scratch),
        DStorageRequestResult::err(E_INVALIDARG, "dst_invalid_pfn", 0xBAD0_0010)
    );

    let mut dst_oob = QueuedRequestXbox {
        dst_pages: Some(Vec::new()),
        ..bad_dst_pfn
    };
    assert_eq!(
        execute_request_xbox(&mut dst_oob, &mut scratch),
        DStorageRequestResult::err(E_INVALIDARG, "dst_out_of_bounds", 0)
    );

    // Closed file source.
    let temp_dir =
        std::env::temp_dir().join(format!("nyxia-hle-dstorage-unit-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&temp_dir);
    std::fs::create_dir_all(&temp_dir).unwrap();
    let file_path = temp_dir.join("f.bin");
    std::fs::write(&file_path, b"0123456789abcdef").unwrap();
    let vfs: Arc<dyn TitleVfs> = Arc::new(nyxia_vfs::LooseDirVfs::open(&temp_dir).unwrap());
    let handle = vfs.open("f.bin").unwrap();
    let file_obj = DStorageFileObject {
        lp_vtbl: dstorage_file_vtbl(),
        refcount: AtomicU32::new(1),
        vfs,
        handle,
        file_size: 16,
        closed: AtomicBool::new(true),
    };
    let mut closed_req = QueuedRequestXbox {
        req: DStorageRequestXbox {
            options: DStorageRequestOptionsXbox::new(0, false, 0, 0, false, false),
            destination: DStorageRequestDestinationXbox {
                destination: dst.as_mut_ptr() as *mut c_void,
            },
            destination_size: 16,
            source: DStorageRequestSourceXbox {
                file: DStorageRequestSourceFileXbox {
                    file: (&file_obj as *const DStorageFileObject) as *mut c_void,
                    file_offset: 0,
                },
            },
            source_size: 16,
            intermediate_size: 0,
            cancellation_tag: 0,
            name: std::ptr::null(),
        },
        dst_pages: None,
        dst_page_offset: 0,
        src_pages: None,
        src_page_offset: 0,
        enqueue_error: None,
        bcpack_tables: None,
        pages_refreshed: false,
        _file_ref: None,
    };
    assert_eq!(
        execute_request_xbox(&mut closed_req, &mut scratch),
        DStorageRequestResult::err(E_INVALIDARG, "src_file_closed", 0)
    );
    file_obj.closed.store(false, Ordering::Release);
    let mut eof_req = QueuedRequestXbox {
        req: DStorageRequestXbox {
            source: DStorageRequestSourceXbox {
                file: DStorageRequestSourceFileXbox {
                    file: (&file_obj as *const DStorageFileObject) as *mut c_void,
                    file_offset: 12,
                },
            },
            ..closed_req.req
        },
        ..closed_req
    };
    assert_eq!(
        execute_request_xbox(&mut eof_req, &mut scratch),
        DStorageRequestResult::err(E_HANDLE_EOF, "src_eof", 16)
    );
    let _ = std::fs::remove_dir_all(&temp_dir);
}

#[test]
fn status_get_hresult_traces_failures_only_and_respects_cap() {
    struct TraceRestore(bool);
    impl Drop for TraceRestore {
        fn drop(&mut self) {
            crate::trace::clear_hle_trace();
            crate::trace::set_hle_trace_stderr(self.0);
        }
    }

    let _lock = crate::trace::lock_trace_for_test();
    let _restore = TraceRestore(crate::trace::hle_trace_stderr_enabled());
    crate::trace::clear_hle_trace();

    let arr = Box::new(DStorageStatusArrayObject::from_entries(&[
        (true, S_OK),
        (true, E_NOTIMPL),
    ]));
    let raw = Box::into_raw(arr) as *mut c_void;
    let expected_this = format!("this={:#x}", raw as usize);
    let matching_entries = || -> Vec<String> {
        crate::trace::recent_hle_calls(crate::trace::HLE_TRACE_CAPACITY)
            .into_iter()
            .filter(|entry| {
                entry.contains("IDStorageStatusArray::GetHResult") && entry.contains(&expected_this)
            })
            .collect()
    };

    // Tracing disabled: failing GetHResult stays silent and consumes no budget.
    crate::trace::set_hle_trace_stderr(false);
    // SAFETY: `raw` is a live `DStorageStatusArrayObject`.
    assert_eq!(unsafe { status_get_hresult(raw, 1) }, E_NOTIMPL);
    assert!(matching_entries().is_empty());

    // Tracing enabled: S_OK is silent; failing entries log (this, index, hr).
    crate::trace::set_hle_trace_stderr(true);
    // SAFETY: `raw` is a live `DStorageStatusArrayObject`.
    assert_eq!(unsafe { status_get_hresult(raw, 0) }, S_OK);
    assert!(matching_entries().is_empty());

    // SAFETY: `raw` is a live `DStorageStatusArrayObject`.
    assert_eq!(unsafe { status_get_hresult(raw, 1) }, E_NOTIMPL);
    // Out-of-range index returns E_INVALIDARG (< 0) and is traced.
    assert_eq!(unsafe { status_get_hresult(raw, 9) }, E_INVALIDARG);

    let entries = matching_entries();
    assert_eq!(entries.len(), 2);
    assert!(
        entries[0].contains(&expected_this)
            && entries[0].contains("index=1")
            && entries[0].contains(&format!("{E_NOTIMPL:#x}")),
        "unexpected trace line: {:?}",
        entries[0]
    );
    assert!(
        entries[1].contains(&expected_this)
            && entries[1].contains("index=9")
            && entries[1].contains(&format!("{E_INVALIDARG:#x}")),
        "unexpected trace line: {:?}",
        entries[1]
    );

    // Cap enforcement at HLE_DSTORAGE_STATUS_ERROR_TRACE_LIMIT.
    crate::trace::clear_hle_trace();
    for _ in 0..(crate::trace::HLE_DSTORAGE_STATUS_ERROR_TRACE_LIMIT + 5) {
        // SAFETY: `raw` is a live `DStorageStatusArrayObject`.
        assert_eq!(unsafe { status_get_hresult(raw, 1) }, E_NOTIMPL);
    }
    let capped = matching_entries();
    assert_eq!(
        capped.len(),
        crate::trace::HLE_DSTORAGE_STATUS_ERROR_TRACE_LIMIT
    );

    // SAFETY: `raw` was created via `Box::into_raw` with refcount 1.
    assert_eq!(unsafe { status_release(raw) }, 0);
}

pub(crate) fn lock_and_reset_telemetry_for_test() -> std::sync::MutexGuard<'static, ()> {
    // Hold the shared trace test lock so queue HLE traces emitted by these tests never
    // interleave with tests asserting exact global HLE trace ring contents, and so global
    // DirectStorage telemetry deltas are serialized cleanly across parallel tests.
    let guard = crate::trace::lock_trace_for_test();
    super::failures::reset_for_test();
    TELEMETRY_STATUS_ENQUEUED.store(0, Ordering::Relaxed);
    TELEMETRY_STATUS_COMPLETED_OK.store(0, Ordering::Relaxed);
    TELEMETRY_STATUS_COMPLETED_ERR.store(0, Ordering::Relaxed);
    TELEMETRY_EVENT_ENQUEUED.store(0, Ordering::Relaxed);
    TELEMETRY_EVENT_SIGNALED.store(0, Ordering::Relaxed);
    TELEMETRY_EVENT_FAILED.store(0, Ordering::Relaxed);
    TELEMETRY_SIGNAL_ENQUEUED.store(0, Ordering::Relaxed);
    TELEMETRY_SIGNAL_SIGNALED.store(0, Ordering::Relaxed);
    TELEMETRY_SIGNAL_FAILED.store(0, Ordering::Relaxed);
    for mode in 0..DSTORAGE_BCPACK_MODE_COUNT {
        TELEMETRY_BCPACK_REQUESTS[mode].store(0, Ordering::Relaxed);
        TELEMETRY_BCPACK_DST_BYTES[mode].store(0, Ordering::Relaxed);
        TELEMETRY_BCPACK_DST_PHYS_REQUESTS[mode].store(0, Ordering::Relaxed);
        TELEMETRY_BCPACK_COMPLETED[mode].store(0, Ordering::Relaxed);
        TELEMETRY_BCPACK_FAILED[mode].store(0, Ordering::Relaxed);
        TELEMETRY_BCPACK_MISSING_TABLES[mode].store(0, Ordering::Relaxed);
    }
    set_bcpack_tables(None);
    TELEMETRY_BCPACK_DST_SATURATED.store(false, Ordering::Relaxed);
    if let Some(tracker) = TELEMETRY_BCPACK_DISTINCT_DST.get() {
        tracker.lock().unwrap_or_else(|e| e.into_inner()).clear();
    }
    guard
}

/// Mock Win64 COM `ID3D12Fence` vtable covering slots `0..=10` (`Signal` at `+0x50`).
#[repr(C)]
struct MockFenceVtbl {
    query_interface: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const u8, *mut *mut c_void) -> i32
    ),
    add_ref: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32),
    release: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32),
    reserved_slots: [usize; 7],
    signal: Option<nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u64) -> i32)>,
}

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(std::mem::size_of::<MockFenceVtbl>() == 11 * 8);
    assert!(std::mem::offset_of!(MockFenceVtbl, add_ref) == 0x08);
    assert!(std::mem::offset_of!(MockFenceVtbl, release) == 0x10);
    assert!(std::mem::offset_of!(MockFenceVtbl, signal) == 0x50);
};

type SignalObserver = Box<dyn Fn(u64) + Send + Sync>;

struct MockFenceLog {
    add_ref_calls: AtomicU32,
    release_calls: AtomicU32,
    dropped: AtomicBool,
    signals: Mutex<Vec<u64>>,
}

impl MockFenceLog {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            add_ref_calls: AtomicU32::new(0),
            release_calls: AtomicU32::new(0),
            dropped: AtomicBool::new(false),
            signals: Mutex::new(Vec::new()),
        })
    }

    fn signals(&self) -> Vec<u64> {
        self.signals
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }
}

#[repr(C)]
struct MockFenceObject {
    lp_vtbl: *const MockFenceVtbl,
    refcount: AtomicU32,
    signal_hr: i32,
    log: Arc<MockFenceLog>,
    observer: Option<SignalObserver>,
}

nyxia_guest_fn! {
unsafe extern "win64" fn mock_fence_qi(
    _this: *mut c_void,
    _riid: *const u8,
    ppv: *mut *mut c_void,
) -> i32 {
    if !ppv.is_null() {
        // SAFETY: caller passed writable `ppv`.
        unsafe { *ppv = std::ptr::null_mut() };
    }
    E_NOINTERFACE
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn mock_fence_add_ref(this: *mut c_void) -> u32 {
    if this.is_null() {
        return 0;
    }
    // SAFETY: `this` is a live `MockFenceObject`.
    let obj = unsafe { &*(this as *const MockFenceObject) };
    obj.log.add_ref_calls.fetch_add(1, Ordering::AcqRel);
    obj.refcount.fetch_add(1, Ordering::AcqRel) + 1
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn mock_fence_release(this: *mut c_void) -> u32 {
    if this.is_null() {
        return 0;
    }
    // SAFETY: `this` is a live `MockFenceObject`.
    let obj = unsafe { &*(this as *const MockFenceObject) };
    obj.log.release_calls.fetch_add(1, Ordering::AcqRel);
    let prev = obj.refcount.fetch_sub(1, Ordering::AcqRel);
    if prev == 1 {
        obj.log.dropped.store(true, Ordering::Release);
        // SAFETY: `this` was allocated with `Box::into_raw` and refcount reached 0.
        unsafe { drop(Box::from_raw(this as *mut MockFenceObject)) };
        0
    } else {
        prev - 1
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn mock_fence_signal(this: *mut c_void, value: u64) -> i32 {
    if this.is_null() {
        return E_POINTER;
    }
    // SAFETY: `this` is a live `MockFenceObject`.
    let obj = unsafe { &*(this as *const MockFenceObject) };
    obj.log
        .signals
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(value);
    if let Some(ref obs) = obj.observer {
        obs(value);
    }
    obj.signal_hr
}
}

static MOCK_FENCE_VTBL: MockFenceVtbl = MockFenceVtbl {
    query_interface: mock_fence_qi,
    add_ref: mock_fence_add_ref,
    release: mock_fence_release,
    reserved_slots: [0; 7],
    signal: Some(mock_fence_signal),
};

static MOCK_FENCE_NULL_SIGNAL_VTBL: MockFenceVtbl = MockFenceVtbl {
    query_interface: mock_fence_qi,
    add_ref: mock_fence_add_ref,
    release: mock_fence_release,
    reserved_slots: [0; 7],
    signal: None,
};

fn make_mock_fence(
    vtbl: *const MockFenceVtbl,
    signal_hr: i32,
    observer: Option<SignalObserver>,
) -> (*mut c_void, Arc<MockFenceLog>) {
    let log = MockFenceLog::new();
    let fence = Box::new(MockFenceObject {
        lp_vtbl: vtbl,
        refcount: AtomicU32::new(1),
        signal_hr,
        log: Arc::clone(&log),
        observer,
    });
    (Box::into_raw(fence) as *mut c_void, log)
}

fn make_test_queue(flavor: QueueFlavor) -> *mut c_void {
    let mut ptr: *mut c_void = std::ptr::null_mut();
    // SAFETY: `&mut ptr` is writable.
    unsafe {
        create_queue_impl(flavor, DStorageQueueDesc::default(), 0, &mut ptr);
    }
    ptr
}

fn make_test_status_array(capacity: usize) -> *mut c_void {
    Box::into_raw(Box::new(DStorageStatusArrayObject::new(capacity))) as *mut c_void
}

fn make_test_kernel_and_file(
    tag: &str,
    contents: &[u8],
) -> (Arc<KernelContext>, std::path::PathBuf, *mut c_void) {
    let temp_dir =
        std::env::temp_dir().join(format!("nyxia-hle-dstorage-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&temp_dir);
    std::fs::create_dir_all(&temp_dir).unwrap();
    std::fs::write(temp_dir.join("data.bin"), contents).unwrap();
    let vfs: Arc<dyn TitleVfs> = Arc::new(nyxia_vfs::LooseDirVfs::open(&temp_dir).unwrap());
    let handle = vfs.open("data.bin").unwrap();
    let file_obj = Box::new(DStorageFileObject {
        lp_vtbl: dstorage_file_vtbl(),
        refcount: AtomicU32::new(1),
        vfs: Arc::clone(&vfs),
        handle,
        file_size: contents.len() as u64,
        closed: AtomicBool::new(false),
    });
    let mem: Arc<dyn nyxia_os::HostMemory> = Arc::from(nyxia_os::default_memory());
    let clock: Arc<dyn nyxia_os::HostClock> = Arc::from(nyxia_os::default_clock());
    let ctx = KernelContext::new(vfs, mem, clock);
    (ctx, temp_dir, Box::into_raw(file_obj) as *mut c_void)
}

#[test]
fn enqueue_signal_executes_in_order_on_windows_and_xbox_queues() {
    let _tlock = lock_and_reset_telemetry_for_test();
    let file_bytes = b"DSTORAGE_SIGNAL!";
    let mem_bytes = b"SECOND_TRANSFER!";
    let (ctx, temp_dir, file_ptr) = make_test_kernel_and_file("order", file_bytes);
    let _kguard = KernelContext::enter(&ctx);

    for flavor in [QueueFlavor::Windows, QueueFlavor::Xbox] {
        let queue_ptr = make_test_queue(flavor);
        let status_ptr = make_test_status_array(2);
        let event_h = ctx.create_event(true, false);

        let mut dst1 = [0u8; 16];
        let mut dst2 = [0u8; 16];
        let dst1_addr = dst1.as_ptr() as usize;
        let dst2_addr = dst2.as_ptr() as usize;
        let status_addr = status_ptr as usize;
        let ctx_obs = Arc::clone(&ctx);
        let order_log = Arc::new(Mutex::new(Vec::<&'static str>::new()));
        let order_obs = Arc::clone(&order_log);

        let (fence_ptr, fence_log) = make_mock_fence(
            &MOCK_FENCE_VTBL,
            S_OK,
            Some(Box::new(move |val| {
                // SAFETY: `dst1_addr` and `dst2_addr` point to live 16-byte buffers on this stack.
                let b1 = unsafe { std::slice::from_raw_parts(dst1_addr as *const u8, 16) };
                let b2 = unsafe { std::slice::from_raw_parts(dst2_addr as *const u8, 16) };
                // SAFETY: `status_addr` is a live `DStorageStatusArrayObject`.
                let st0 = unsafe { status_is_complete(status_addr as *mut c_void, 0) };
                let st1 = unsafe { status_is_complete(status_addr as *mut c_void, 1) };
                let ev_signaled = ctx_obs.wait_for_single_object(event_h, 0) == 0;
                let mut log = order_obs.lock().unwrap_or_else(|e| e.into_inner());
                match val {
                    10 => {
                        assert_eq!(b1, file_bytes, "first read must complete before signal(10)");
                        assert_eq!(b2, &[0u8; 16], "second read must not run before signal(10)");
                        assert!(st0, "status[0] must complete before signal(10)");
                        assert!(!st1, "status[1] must not complete before signal(10)");
                        assert!(!ev_signaled, "event must not be signaled before signal(10)");
                        log.push("sig10_ok");
                    }
                    20 => {
                        assert_eq!(b2, mem_bytes, "second read must complete before signal(20)");
                        assert!(ev_signaled, "event must be signaled before signal(20)");
                        assert!(!st1, "status[1] must not complete before signal(20)");
                        log.push("sig20_ok");
                    }
                    other => panic!("unexpected fence signal value {other}"),
                }
            })),
        );

        // SAFETY: all pointers are live test objects.
        unsafe {
            match flavor {
                QueueFlavor::Windows => {
                    let req1 = DStorageRequest {
                        options: DStorageRequestOptions::new(
                            DSTORAGE_REQUEST_SOURCE_FILE,
                            DSTORAGE_REQUEST_DESTINATION_MEMORY,
                            0,
                        ),
                        source: DStorageSource {
                            file: DStorageSourceFile {
                                source: file_ptr,
                                offset: 0,
                                size: file_bytes.len() as u32,
                            },
                        },
                        destination: DStorageDestination {
                            memory: DStorageDestinationMemory {
                                buffer: dst1.as_mut_ptr() as *mut c_void,
                                size: dst1.len() as u32,
                            },
                        },
                        uncompressed_size: file_bytes.len() as u32,
                        cancellation_tag: 1,
                        name: std::ptr::null(),
                    };
                    let req2 = DStorageRequest {
                        options: DStorageRequestOptions::new(
                            DSTORAGE_REQUEST_SOURCE_MEMORY,
                            DSTORAGE_REQUEST_DESTINATION_MEMORY,
                            0,
                        ),
                        source: DStorageSource {
                            memory: DStorageSourceMemory {
                                source: mem_bytes.as_ptr() as *const c_void,
                                size: mem_bytes.len() as u32,
                            },
                        },
                        destination: DStorageDestination {
                            memory: DStorageDestinationMemory {
                                buffer: dst2.as_mut_ptr() as *mut c_void,
                                size: dst2.len() as u32,
                            },
                        },
                        uncompressed_size: mem_bytes.len() as u32,
                        cancellation_tag: 2,
                        name: std::ptr::null(),
                    };
                    let vtbl = &*(*(queue_ptr as *const *const IDStorageQueueVtbl));
                    (vtbl.enqueue_request)(queue_ptr, &req1);
                    (vtbl.enqueue_status)(queue_ptr, status_ptr, 0);
                    (vtbl.enqueue_signal)(queue_ptr, fence_ptr, 10);
                    (vtbl.enqueue_set_event)(queue_ptr, event_h as usize as *mut c_void);
                    (vtbl.enqueue_request)(queue_ptr, &req2);
                    (vtbl.enqueue_signal)(queue_ptr, fence_ptr, 20);
                    (vtbl.enqueue_status)(queue_ptr, status_ptr, 1);
                }
                QueueFlavor::Xbox | QueueFlavor::Xbox1 => {
                    let req1 = DStorageRequestXbox {
                        options: DStorageRequestOptionsXbox::new(0, false, 0, 0, false, false),
                        destination: DStorageRequestDestinationXbox {
                            destination: dst1.as_mut_ptr() as *mut c_void,
                        },
                        destination_size: dst1.len() as u32,
                        source: DStorageRequestSourceXbox {
                            file: DStorageRequestSourceFileXbox {
                                file: file_ptr,
                                file_offset: 0,
                            },
                        },
                        source_size: file_bytes.len() as u32,
                        intermediate_size: 0,
                        cancellation_tag: 1,
                        name: std::ptr::null(),
                    };
                    let req2 = DStorageRequestXbox {
                        options: DStorageRequestOptionsXbox::new(1, false, 0, 0, false, false),
                        destination: DStorageRequestDestinationXbox {
                            destination: dst2.as_mut_ptr() as *mut c_void,
                        },
                        destination_size: dst2.len() as u32,
                        source: DStorageRequestSourceXbox {
                            source: mem_bytes.as_ptr() as *const c_void,
                        },
                        source_size: mem_bytes.len() as u32,
                        intermediate_size: 0,
                        cancellation_tag: 2,
                        name: std::ptr::null(),
                    };
                    let vtbl = &*(*(queue_ptr as *const *const IDStorageQueueX2Vtbl));
                    (vtbl.enqueue_request)(queue_ptr, &req1);
                    (vtbl.enqueue_status)(queue_ptr, status_ptr, 0);
                    (vtbl.enqueue_signal)(queue_ptr, fence_ptr, 10);
                    (vtbl.enqueue_set_event)(queue_ptr, event_h as usize as *mut c_void);
                    (vtbl.enqueue_request)(queue_ptr, &req2);
                    (vtbl.enqueue_signal)(queue_ptr, fence_ptr, 20);
                    (vtbl.enqueue_status)(queue_ptr, status_ptr, 1);
                }
            }

            // Both enqueued signals incremented AddRef and have not fired yet.
            assert_eq!(fence_log.add_ref_calls.load(Ordering::Acquire), 2);
            assert_eq!(fence_log.release_calls.load(Ordering::Acquire), 0);
            assert!(fence_log.signals().is_empty());

            match flavor {
                QueueFlavor::Windows => {
                    let vtbl = &*(*(queue_ptr as *const *const IDStorageQueueVtbl));
                    (vtbl.submit)(queue_ptr);
                }
                QueueFlavor::Xbox | QueueFlavor::Xbox1 => {
                    let vtbl = &*(*(queue_ptr as *const *const IDStorageQueueX2Vtbl));
                    (vtbl.submit)(queue_ptr);
                    wait_status_complete(status_ptr, 1);
                    wait_queue_idle(queue_ptr);
                }
            }

            assert!(status_is_complete(status_ptr, 0));
            assert!(status_is_complete(status_ptr, 1));
            assert_eq!(status_get_hresult(status_ptr, 0), S_OK);
            assert_eq!(status_get_hresult(status_ptr, 1), S_OK);
            assert_eq!(fence_log.signals(), vec![10, 20]);
            assert_eq!(
                *order_log.lock().unwrap_or_else(|e| e.into_inner()),
                vec!["sig10_ok", "sig20_ok"]
            );
            assert_eq!(fence_log.add_ref_calls.load(Ordering::Acquire), 2);
            assert_eq!(fence_log.release_calls.load(Ordering::Acquire), 2);
            assert!(!fence_log.dropped.load(Ordering::Acquire));

            // Release queue, status array, and caller's own fence ref.
            assert_eq!(queue_release(queue_ptr), 0);
            assert_eq!(status_release(status_ptr), 0);
            assert_eq!(mock_fence_release(fence_ptr), 0);
            assert!(fence_log.dropped.load(Ordering::Acquire));
        }
        let _ = ctx.close_handle(event_h);
    }

    // SAFETY: `file_ptr` has refcount 1.
    assert_eq!(unsafe { file_release(file_ptr) }, 0);
    let _ = std::fs::remove_dir_all(&temp_dir);
}

#[test]
fn enqueue_signal_balances_refs_across_close_drop_early_release_and_cancel() {
    let _tlock = lock_and_reset_telemetry_for_test();

    // 1. Close drains pending signals and releases COM refs without signaling.
    {
        let queue_ptr = make_test_queue(QueueFlavor::Xbox);
        let (fence_ptr, log) = make_mock_fence(&MOCK_FENCE_VTBL, S_OK, None);
        // SAFETY: live test objects.
        unsafe {
            queue_enqueue_signal(queue_ptr, fence_ptr, 100);
            queue_enqueue_signal(queue_ptr, fence_ptr, 200);
            assert_eq!(log.add_ref_calls.load(Ordering::Acquire), 2);
            assert_eq!(log.release_calls.load(Ordering::Acquire), 0);

            queue_close(queue_ptr);
            assert!(log.signals().is_empty());
            assert_eq!(log.release_calls.load(Ordering::Acquire), 2);
            assert!(!log.dropped.load(Ordering::Acquire));

            assert_eq!(queue_release(queue_ptr), 0);
            assert_eq!(log.release_calls.load(Ordering::Acquire), 2);
            assert_eq!(mock_fence_release(fence_ptr), 0);
            assert!(log.dropped.load(Ordering::Acquire));
        }
    }

    // 2. Final Release/drop of an unsubmitted, unclosed queue releases held fence refs.
    {
        let queue_ptr = make_test_queue(QueueFlavor::Windows);
        let (fence_ptr, log) = make_mock_fence(&MOCK_FENCE_VTBL, S_OK, None);
        // SAFETY: live test objects.
        unsafe {
            queue_enqueue_signal(queue_ptr, fence_ptr, 300);
            assert_eq!(log.add_ref_calls.load(Ordering::Acquire), 1);
            assert_eq!(log.release_calls.load(Ordering::Acquire), 0);

            assert_eq!(queue_release(queue_ptr), 0);
            assert!(log.signals().is_empty());
            assert_eq!(log.release_calls.load(Ordering::Acquire), 1);
            assert!(!log.dropped.load(Ordering::Acquire));

            assert_eq!(mock_fence_release(fence_ptr), 0);
            assert!(log.dropped.load(Ordering::Acquire));
        }
    }

    // 3. Caller releases its own fence ref before Submit: queue's ref keeps fence alive
    //    through Signal and frees it cleanly on the post-Signal Release.
    {
        let queue_ptr = make_test_queue(QueueFlavor::Xbox);
        let (fence_ptr, log) = make_mock_fence(&MOCK_FENCE_VTBL, S_OK, None);
        // SAFETY: live test objects.
        unsafe {
            queue_enqueue_signal(queue_ptr, fence_ptr, 42);
            assert_eq!(log.add_ref_calls.load(Ordering::Acquire), 1);
            // Caller drops its own reference: refcount 2 -> 1 (still alive).
            assert_eq!(mock_fence_release(fence_ptr), 1);
            assert!(!log.dropped.load(Ordering::Acquire));

            queue_submit(queue_ptr);
            wait_queue_idle(queue_ptr);
            assert_eq!(log.signals(), vec![42]);
            assert_eq!(log.release_calls.load(Ordering::Acquire), 2);
            assert!(log.dropped.load(Ordering::Acquire));

            assert_eq!(queue_release(queue_ptr), 0);
        }
    }

    // 4. CancelRequestsWithTag cancels matching requests while retaining Signal ops.
    {
        let queue_ptr = make_test_queue(QueueFlavor::Xbox);
        let (fence_ptr, log) = make_mock_fence(&MOCK_FENCE_VTBL, S_OK, None);
        let src = [0xAAu8; 8];
        let mut dst = [0u8; 8];
        let req = DStorageRequestXbox {
            options: DStorageRequestOptionsXbox::new(1, false, 0, 0, false, false),
            destination: DStorageRequestDestinationXbox {
                destination: dst.as_mut_ptr() as *mut c_void,
            },
            destination_size: 8,
            source: DStorageRequestSourceXbox {
                source: src.as_ptr() as *const c_void,
            },
            source_size: 8,
            intermediate_size: 0,
            cancellation_tag: 0xABCD,
            name: std::ptr::null(),
        };
        // SAFETY: live test objects.
        unsafe {
            queue_enqueue_request_xbox(queue_ptr, &req);
            queue_enqueue_signal(queue_ptr, fence_ptr, 77);
            queue_cancel_requests_with_tag(queue_ptr, 0xFFFF, 0xABCD);
            queue_submit(queue_ptr);
            wait_queue_idle(queue_ptr);

            assert_eq!(dst, [0u8; 8], "cancelled request must not execute");
            assert_eq!(
                log.signals(),
                vec![77],
                "Signal must survive CancelRequestsWithTag"
            );
            assert_eq!(log.add_ref_calls.load(Ordering::Acquire), 1);
            assert_eq!(log.release_calls.load(Ordering::Acquire), 1);
            assert_eq!(queue_release(queue_ptr), 0);
            assert_eq!(mock_fence_release(fence_ptr), 0);
            assert!(log.dropped.load(Ordering::Acquire));
        }
    }
}

#[test]
fn enqueue_signal_guards_null_closed_and_failure_paths() {
    let _tlock = lock_and_reset_telemetry_for_test();
    let queue_ptr = make_test_queue(QueueFlavor::Xbox);
    let (valid_fence, valid_log) = make_mock_fence(&MOCK_FENCE_VTBL, S_OK, None);

    // Null `this` and null `fence` are ignored without touching refcounts or telemetry.
    // SAFETY: intentionally exercising null pointer guards.
    unsafe {
        queue_enqueue_signal(std::ptr::null_mut(), valid_fence, 1);
        queue_enqueue_signal(queue_ptr, std::ptr::null_mut(), 2);
    }
    assert_eq!(valid_log.add_ref_calls.load(Ordering::Acquire), 0);
    let snap = dstorage_telemetry_snapshot();
    assert_eq!(snap.signal_enqueued, 0);

    // Null vtable pointer: enqueued, Submit records `signal_failed`, no crash.
    let mut null_vtbl_obj: *const MockFenceVtbl = std::ptr::null();
    let null_vtbl_ptr = (&mut null_vtbl_obj as *mut *const MockFenceVtbl) as *mut c_void;
    // Null Signal slot (slot 10 = None) with valid AddRef/Release.
    let (null_slot_fence, null_slot_log) =
        make_mock_fence(&MOCK_FENCE_NULL_SIGNAL_VTBL, S_OK, None);
    // Failing HRESULT from Signal slot 10.
    let (fail_hr_fence, fail_hr_log) = make_mock_fence(&MOCK_FENCE_VTBL, E_FAIL, None);

    // SAFETY: all test fence objects are live for the duration of the calls.
    unsafe {
        queue_enqueue_signal(queue_ptr, null_vtbl_ptr, 10);
        queue_enqueue_signal(queue_ptr, null_slot_fence, 20);
        queue_enqueue_signal(queue_ptr, fail_hr_fence, 30);
        queue_submit(queue_ptr);
        wait_queue_idle(queue_ptr);
    }

    assert_eq!(null_slot_log.add_ref_calls.load(Ordering::Acquire), 1);
    assert_eq!(null_slot_log.release_calls.load(Ordering::Acquire), 1);
    assert_eq!(fail_hr_log.add_ref_calls.load(Ordering::Acquire), 1);
    assert_eq!(fail_hr_log.release_calls.load(Ordering::Acquire), 1);
    assert_eq!(fail_hr_log.signals(), vec![30]);

    let snap = dstorage_telemetry_snapshot();
    assert_eq!(snap.signal_enqueued, 3);
    assert_eq!(snap.signal_signaled, 0);
    assert_eq!(snap.signal_failed, 3);

    // Closed queue ignores EnqueueSignal without AddRef or incrementing telemetry.
    // SAFETY: live test objects.
    unsafe {
        queue_close(queue_ptr);
        queue_enqueue_signal(queue_ptr, valid_fence, 99);
        assert_eq!(valid_log.add_ref_calls.load(Ordering::Acquire), 0);
        assert_eq!(dstorage_telemetry_snapshot().signal_enqueued, 3);

        assert_eq!(queue_release(queue_ptr), 0);
        assert_eq!(mock_fence_release(valid_fence), 0);
        assert_eq!(mock_fence_release(null_slot_fence), 0);
        assert_eq!(mock_fence_release(fail_hr_fence), 0);
    }
}

#[test]
fn telemetry_snapshot_tracks_status_event_signal_and_bcpack_modes() {
    let _tlock = lock_and_reset_telemetry_for_test();
    let queue_ptr = make_test_queue(QueueFlavor::Xbox);
    let status_ptr = make_test_status_array(2);
    let (ok_fence, _) = make_mock_fence(&MOCK_FENCE_VTBL, S_OK, None);
    let (fail_fence, _) = make_mock_fence(&MOCK_FENCE_VTBL, E_FAIL, None);

    // 1. Event without KernelContext fails cleanly and increments `event_failed`.
    // SAFETY: live test queue.
    unsafe {
        queue_enqueue_set_event(queue_ptr, 0x1000usize as *mut c_void);
        queue_submit(queue_ptr);
        wait_queue_idle(queue_ptr);
    }
    let snap1 = dstorage_telemetry_snapshot();
    assert_eq!(snap1.event_enqueued, 1);
    assert_eq!(snap1.event_signaled, 0);
    assert_eq!(snap1.event_failed, 1);

    // 2. With active KernelContext: valid event succeeds, bogus event fails;
    //    status ok, status err (from BCPack E_NOTIMPL), status out-of-range err;
    //    signal ok + signal fail; BCPack modes 1, 3, 8, 15 (virtual + physical + null).
    let (ctx, temp_dir, file_ptr) = make_test_kernel_and_file("telemetry", b"01234567");
    let _kguard = KernelContext::enter(&ctx);
    let valid_ev = ctx.create_event(true, false);

    // Allocate 3 contiguous 4 KiB pages on the heap so we have 2 guaranteed distinct pages.
    let mut virt_buf = vec![0u8; 3 * 4096];
    let base_addr = virt_buf.as_mut_ptr() as usize;
    let page0_off = (4096 - (base_addr % 4096)) % 4096;
    let page0_ptr = unsafe { virt_buf.as_mut_ptr().add(page0_off) };
    let page0_same_ptr = unsafe { page0_ptr.add(64) };
    let page1_ptr = unsafe { page0_ptr.add(4096) };
    let page0_num = (page0_ptr as usize) >> 12;

    // Distinct physical PFNs, including one numerically equal to `page0_num` to prove
    // the physical-bit tag keeps physical and virtual namespaces distinct!
    let pfn_a = [0x0020_0010usize];
    let pfn_b = [page0_num];
    let src_ok = [0x55u8; 16];
    let mut dst_ok = [0u8; 16];

    let ok_req = DStorageRequestXbox {
        options: DStorageRequestOptionsXbox::new(1, false, 0, 0, false, false),
        destination: DStorageRequestDestinationXbox {
            destination: dst_ok.as_mut_ptr() as *mut c_void,
        },
        destination_size: 16,
        source: DStorageRequestSourceXbox {
            source: src_ok.as_ptr() as *const c_void,
        },
        source_size: 16,
        intermediate_size: 0,
        cancellation_tag: 0,
        name: std::ptr::null(),
    };
    let bcpack_m1_p0_a = DStorageRequestXbox {
        options: DStorageRequestOptionsXbox::new(1, false, 1, 0, false, false),
        destination: DStorageRequestDestinationXbox {
            destination: page0_ptr as *mut c_void,
        },
        destination_size: 1024,
        source: DStorageRequestSourceXbox {
            source: src_ok.as_ptr() as *const c_void,
        },
        source_size: 16,
        intermediate_size: 0,
        cancellation_tag: 0,
        name: std::ptr::null(),
    };
    let bcpack_m1_p0_b = DStorageRequestXbox {
        destination: DStorageRequestDestinationXbox {
            destination: page0_same_ptr as *mut c_void,
        },
        destination_size: 2048,
        ..bcpack_m1_p0_a
    };
    let bcpack_m1_p1 = DStorageRequestXbox {
        destination: DStorageRequestDestinationXbox {
            destination: page1_ptr as *mut c_void,
        },
        destination_size: 4096,
        ..bcpack_m1_p0_a
    };
    let bcpack_m3_phys_a1 = DStorageRequestXbox {
        options: DStorageRequestOptionsXbox::new(1, false, 3, 0, true, false),
        destination: DStorageRequestDestinationXbox {
            pages: DStorageRequestDestinationPagesXbox {
                destination_page_array: pfn_a.as_ptr(),
                destination_page_offset: 0,
            },
        },
        destination_size: 8192,
        ..bcpack_m1_p0_a
    };
    let bcpack_m3_phys_a2 = DStorageRequestXbox {
        destination_size: 4096,
        ..bcpack_m3_phys_a1
    };
    let bcpack_m8_phys_b = DStorageRequestXbox {
        options: DStorageRequestOptionsXbox::new(1, false, 8, 0, true, false),
        destination: DStorageRequestDestinationXbox {
            pages: DStorageRequestDestinationPagesXbox {
                destination_page_array: pfn_b.as_ptr(),
                destination_page_offset: 0,
            },
        },
        destination_size: 512,
        ..bcpack_m1_p0_a
    };
    // Mode 15 (max 4-bit value) with null page array: tests bounds safety & null guard.
    let bcpack_m15_null_phys = DStorageRequestXbox {
        options: DStorageRequestOptionsXbox::new(1, false, 15, 0, true, false),
        destination: DStorageRequestDestinationXbox {
            pages: DStorageRequestDestinationPagesXbox {
                destination_page_array: std::ptr::null(),
                destination_page_offset: 0,
            },
        },
        destination_size: 256,
        ..bcpack_m1_p0_a
    };

    // SAFETY: live test objects.
    unsafe {
        // Batch 1: OK request -> status[0] (ok), valid event (ok), ok fence (ok).
        queue_enqueue_request_xbox(queue_ptr, &ok_req);
        queue_enqueue_status(queue_ptr, status_ptr, 0);
        queue_enqueue_set_event(queue_ptr, valid_ev as usize as *mut c_void);
        queue_enqueue_signal(queue_ptr, ok_fence, 1);

        // Batch 2: BCPack requests (fail E_NOTIMPL) -> status[1] (err), status[99] (oob err),
        // invalid event (fail), fail fence (fail).
        queue_enqueue_request_xbox(queue_ptr, &bcpack_m1_p0_a);
        queue_enqueue_request_xbox(queue_ptr, &bcpack_m1_p0_b);
        queue_enqueue_request_xbox(queue_ptr, &bcpack_m1_p1);
        queue_enqueue_request_xbox(queue_ptr, &bcpack_m3_phys_a1);
        queue_enqueue_request_xbox(queue_ptr, &bcpack_m3_phys_a2);
        queue_enqueue_request_xbox(queue_ptr, &bcpack_m8_phys_b);
        queue_enqueue_request_xbox(queue_ptr, &bcpack_m15_null_phys);
        queue_enqueue_status(queue_ptr, status_ptr, 1);
        queue_enqueue_status(queue_ptr, status_ptr, 99);
        queue_enqueue_set_event(queue_ptr, 0xDEADusize as *mut c_void);
        queue_enqueue_signal(queue_ptr, fail_fence, 2);

        queue_submit(queue_ptr);

        // Closed queue ignores BCPack enqueue cleanly without mutating telemetry.
        queue_close(queue_ptr);
        queue_enqueue_request_xbox(queue_ptr, &bcpack_m1_p0_a);
    }

    let snap = dstorage_telemetry_snapshot();
    assert_eq!(snap.status_enqueued, 3);
    assert_eq!(snap.status_completed_ok, 1);
    assert_eq!(snap.status_completed_err, 2);

    assert_eq!(snap.event_enqueued, 3);
    assert_eq!(snap.event_signaled, 1);
    assert_eq!(snap.event_failed, 2);

    assert_eq!(snap.signal_enqueued, 2);
    assert_eq!(snap.signal_signaled, 1);
    assert_eq!(snap.signal_failed, 1);

    // Mode 0 (non-BCPack) stays 0; modes 1, 3, 8, 15 record exact counts/bytes/phys.
    assert_eq!(snap.bcpack_requests[0], 0);
    assert_eq!(snap.bcpack_requests[1], 3);
    assert_eq!(snap.bcpack_dst_bytes[1], 1024 + 2048 + 4096);
    assert_eq!(snap.bcpack_dst_phys_requests[1], 0);

    assert_eq!(snap.bcpack_requests[3], 2);
    assert_eq!(snap.bcpack_dst_bytes[3], 8192 + 4096);
    assert_eq!(snap.bcpack_dst_phys_requests[3], 2);

    assert_eq!(snap.bcpack_requests[8], 1);
    assert_eq!(snap.bcpack_dst_bytes[8], 512);
    assert_eq!(snap.bcpack_dst_phys_requests[8], 1);

    assert_eq!(snap.bcpack_requests[15], 1);
    assert_eq!(snap.bcpack_dst_bytes[15], 256);
    assert_eq!(snap.bcpack_dst_phys_requests[15], 1);

    // Distinct destinations: virt(page0), virt(page1), phys(pfn_a), phys(pfn_b) = 4.
    // (`bcpack_m1_p0_b` shares page0; `bcpack_m3_phys_a2` shares pfn_a; `bcpack_m15_null_phys` is null.)
    assert_eq!(snap.bcpack_distinct_dst_count, 4);
    assert!(!snap.distinct_dst_saturated);

    let summary = format_dstorage_telemetry_summary(&snap);
    assert!(summary.contains("status(enq=3, ok=1, err=2)"), "{summary}");
    assert!(summary.contains("event(enq=3, ok=1, fail=2)"), "{summary}");
    assert!(summary.contains("signal(enq=2, ok=1, fail=1)"), "{summary}");
    assert!(
        summary.contains("distinct_dst=4, saturated=false"),
        "{summary}"
    );
    assert!(
        summary.contains("m1:3/7168B/phys=0/ok=0/fail=0/no_tbl=3"),
        "{summary}"
    );
    assert!(
        summary.contains("m3:2/12288B/phys=2/ok=0/fail=0/no_tbl=2"),
        "{summary}"
    );
    assert!(
        summary.contains("m8:1/512B/phys=1/ok=0/fail=1/no_tbl=0"),
        "{summary}"
    );
    assert!(
        summary.contains("m15:1/256B/phys=1/ok=0/fail=1/no_tbl=0"),
        "{summary}"
    );
    assert_eq!(snap.bcpack_missing_tables[1], 3);
    assert_eq!(snap.bcpack_missing_tables[3], 2);
    assert_eq!(snap.bcpack_failed[8], 1);
    assert_eq!(snap.bcpack_failed[15], 1);
    // Privacy check: raw virtual addresses and PFNs must never appear in the summary.
    assert!(!summary.contains(&format!("{:x}", page0_ptr as usize)));
    assert!(!summary.contains(&format!("{:x}", pfn_a[0])));
    assert!(!summary.contains(&format!("{}", pfn_a[0])));

    // Cleanup.
    let _ = ctx.close_handle(valid_ev);
    // SAFETY: live test objects with refcount 1.
    unsafe {
        assert_eq!(queue_release(queue_ptr), 0);
        assert_eq!(status_release(status_ptr), 0);
        assert_eq!(mock_fence_release(ok_fence), 0);
        assert_eq!(mock_fence_release(fail_fence), 0);
        assert_eq!(file_release(file_ptr), 0);
    }
    let _ = std::fs::remove_dir_all(&temp_dir);
}

struct BcPackTablesGuard;
impl Drop for BcPackTablesGuard {
    fn drop(&mut self) {
        set_bcpack_tables(None);
    }
}

struct BcPackFixtureCase {
    mode: BcPackMode,
    src: Vec<u8>,
    expected: Vec<u8>,
}

fn build_synthetic_bcpack_fixture() -> (BcPackTableSet, Vec<BcPackFixtureCase>) {
    use crate::bcpack::tests_modes::{
        encode_chunk_from_lanes, synthetic_bc3_dict, synthetic_bc4_dict, synthetic_bc5_dict,
        synthetic_bc7_controls, synthetic_pair_table, synthetic_quad_table, zig_u8,
    };
    use crate::bcpack::{
        BC1_HISTORY_LEN, BC1_QUADRANT_TABLE_LEN, Bc1Tables, Bc6hState, Bc6hTables, Bc7Control,
        Bc7State, Bc7Tables, BcnState, BcnTables, bc6h, bc7, bcn,
    };

    let bc1_quads: [u8; BC1_QUADRANT_TABLE_LEN] = std::array::from_fn(|i| i as u8);
    let bc1 = Bc1Tables::new([None; BC1_HISTORY_LEN], bc1_quads).unwrap();
    let mut bc1_lanes = vec![vec![0u8; 1]; 12];
    bc1_lanes[2][0] = 2; // R0 delta = +1
    bc1_lanes[8][0] = 5; // TL quadrant = 5
    let bc1_src = encode_chunk_from_lanes(BcPackMode::Bc1, &bc1_lanes);
    let bc1_exp = vec![0x00, 0x08, 0x00, 0x00, 0x05, 0x00, 0x00, 0x00];

    let bc3 = BcnTables::new(
        BcPackMode::Bc3,
        synthetic_pair_table(),
        synthetic_quad_table(),
        synthetic_bc3_dict(),
    )
    .unwrap();
    let mut bc3_lanes = vec![vec![0u8; 2]; 12];
    bc3_lanes[2][0] = zig_u8(3, 8);
    let bc3_src = encode_chunk_from_lanes(BcPackMode::Bc3, &bc3_lanes);
    let mut bc3_exp = vec![0u8; 16];
    let mut bc3_state = BcnState::default();
    bc3_state.ep[0] = 3;
    bcn::pack_bcn(BcPackMode::Bc3, &bc3_state, &mut bc3_exp).unwrap();

    let bc4 = BcnTables::new(
        BcPackMode::Bc4,
        synthetic_pair_table(),
        [None; bcn::BCN_QUAD_TABLE_LEN],
        synthetic_bc4_dict(),
    )
    .unwrap();
    let mut bc4_lanes = vec![vec![0u8; 1]; 12];
    bc4_lanes[2][0] = zig_u8(1, 8);
    bc4_lanes[3][0] = zig_u8(-1, 8);
    let bc4_src = encode_chunk_from_lanes(BcPackMode::Bc4, &bc4_lanes);
    let mut bc4_exp = [0u8; 8];
    bcn::pack_alpha(1, 255, &[0u8; 16], &mut bc4_exp);

    let bc5 = BcnTables::new(
        BcPackMode::Bc5,
        synthetic_pair_table(),
        [None; bcn::BCN_QUAD_TABLE_LEN],
        synthetic_bc5_dict(),
    )
    .unwrap();
    let mut bc5_lanes = vec![vec![0u8; 2]; 12];
    bc5_lanes[2][0] = zig_u8(2, 8);
    bc5_lanes[2][1] = zig_u8(4, 8);
    let bc5_src = encode_chunk_from_lanes(BcPackMode::Bc5, &bc5_lanes);
    let mut bc5_exp = vec![0u8; 16];
    let mut bc5_state = BcnState::default();
    bc5_state.ep[0] = 2;
    bc5_state.ep[1] = 4;
    bcn::pack_bcn(BcPackMode::Bc5, &bc5_state, &mut bc5_exp).unwrap();

    let bc6h = Bc6hTables::empty();
    let bc6h_lanes = vec![vec![0u8; 2]; 16];
    let bc6h_src = encode_chunk_from_lanes(BcPackMode::Bc6h, &bc6h_lanes);
    let bc6h_exp = bc6h::pack_bc6h(0, 0, &Bc6hState::default())
        .unwrap()
        .to_vec();

    let bc7 = Bc7Tables::new(
        synthetic_bc7_controls(),
        [None; crate::bcpack::DICTIONARY_LEN],
    )
    .unwrap();
    let bc7_lanes = vec![vec![0u8; 2]; 16];
    let bc7_src = encode_chunk_from_lanes(BcPackMode::Bc7, &bc7_lanes);
    let mut bc7_exp = [0u8; 16];
    bc7::pack_bc7(
        Bc7Control::default(),
        &Bc7State {
            subsets: 3,
            ..Bc7State::default()
        },
        &mut bc7_exp,
    )
    .unwrap();

    let set = BcPackTableSet {
        bc1: Some(bc1),
        bc3: Some(bc3),
        bc4: Some(bc4),
        bc5: Some(bc5),
        bc6h: Some(bc6h),
        bc7: Some(bc7),
    };
    let fixtures = vec![
        BcPackFixtureCase {
            mode: BcPackMode::Bc1,
            src: bc1_src,
            expected: bc1_exp,
        },
        BcPackFixtureCase {
            mode: BcPackMode::Bc3,
            src: bc3_src,
            expected: bc3_exp,
        },
        BcPackFixtureCase {
            mode: BcPackMode::Bc4,
            src: bc4_src,
            expected: bc4_exp.to_vec(),
        },
        BcPackFixtureCase {
            mode: BcPackMode::Bc5,
            src: bc5_src,
            expected: bc5_exp,
        },
        BcPackFixtureCase {
            mode: BcPackMode::Bc6h,
            src: bc6h_src,
            expected: bc6h_exp,
        },
        BcPackFixtureCase {
            mode: BcPackMode::Bc7,
            src: bc7_src,
            expected: bc7_exp.to_vec(),
        },
    ];
    (set, fixtures)
}

#[test]
fn queue_xbox_bcpack_decompresses_all_modes_virtual_and_physical() {
    let _guard = lock_and_reset_telemetry_for_test();
    let _tables_guard = BcPackTablesGuard;
    let (table_set, fixtures) = build_synthetic_bcpack_fixture();
    set_bcpack_tables(Some(Arc::new(table_set)));

    let mut num_pages = 1u64;
    let mut dst_pfn = [0u64; 1];
    // SAFETY: valid writable stack pointers for one 64 KiB physical page.
    assert_eq!(
        unsafe {
            crate::gamecore::win64_xmem_allocate_physical_pages(
                0,
                &mut num_pages,
                dst_pfn.as_mut_ptr(),
            )
        },
        1
    );
    let dst_pfn_usize = [dst_pfn[0] as usize];

    let mut queue: *mut c_void = std::ptr::null_mut();
    unsafe {
        create_queue_impl(
            QueueFlavor::Xbox,
            DStorageQueueDesc {
                source_type: DSTORAGE_REQUEST_SOURCE_MEMORY,
                ..DStorageQueueDesc::default()
            },
            0,
            &mut queue,
        );
    }
    let status = make_test_status_array(16);

    let mut slot = 0u32;
    for BcPackFixtureCase {
        mode,
        src,
        expected,
    } in &fixtures
    {
        // Virtual destination.
        let mut dst_virt = vec![0xCCu8; expected.len()];
        let req_virt = DStorageRequestXbox {
            options: DStorageRequestOptionsXbox::new(
                1,
                false,
                u32::from(mode.as_raw()),
                0,
                false,
                false,
            ),
            destination: DStorageRequestDestinationXbox {
                destination: dst_virt.as_mut_ptr() as *mut c_void,
            },
            destination_size: dst_virt.len() as u32,
            source: DStorageRequestSourceXbox {
                source: src.as_ptr() as *const c_void,
            },
            source_size: src.len() as u32,
            intermediate_size: 0,
            cancellation_tag: 0,
            name: std::ptr::null(),
        };
        // Physical destination.
        let sentinel = vec![0xCCu8; expected.len()];
        write_physical_pages(&[dst_pfn[0]], 0, &sentinel).unwrap();
        let req_phys = DStorageRequestXbox {
            options: DStorageRequestOptionsXbox::new(
                1,
                false,
                u32::from(mode.as_raw()),
                0,
                true,
                false,
            ),
            destination: DStorageRequestDestinationXbox {
                pages: DStorageRequestDestinationPagesXbox {
                    destination_page_array: dst_pfn_usize.as_ptr(),
                    destination_page_offset: 0,
                },
            },
            destination_size: expected.len() as u32,
            source: DStorageRequestSourceXbox {
                source: src.as_ptr() as *const c_void,
            },
            source_size: src.len() as u32,
            intermediate_size: 0,
            cancellation_tag: 0,
            name: std::ptr::null(),
        };
        // SAFETY: live queue, status array, and buffers valid across submit.
        unsafe {
            queue_enqueue_request_xbox(queue, &req_virt);
            queue_enqueue_status(queue, status, slot);
            slot += 1;
            queue_enqueue_request_xbox(queue, &req_phys);
            queue_enqueue_status(queue, status, slot);
            slot += 1;
            queue_submit(queue);
            wait_status_complete(status, slot - 1);
            assert_eq!(status_get_hresult(status, slot - 2), S_OK, "{mode:?} virt");
            assert_eq!(status_get_hresult(status, slot - 1), S_OK, "{mode:?} phys");
        }
        assert_eq!(&dst_virt, expected, "{mode:?} virtual output mismatch");
        let mut phys_out = vec![0u8; expected.len()];
        read_physical_pages(&[dst_pfn[0]], 0, &mut phys_out).unwrap();
        assert_eq!(&phys_out, expected, "{mode:?} physical output mismatch");
    }

    // Verify enqueue-time Arc snapshot: clearing tables after enqueue must not break an
    // already-queued BC1 request.
    let BcPackFixtureCase {
        mode: bc1_mode,
        src: bc1_src,
        expected: bc1_exp,
    } = &fixtures[0];
    let mut dst_inflight = vec![0xAAu8; bc1_exp.len()];
    let req_inflight = DStorageRequestXbox {
        options: DStorageRequestOptionsXbox::new(
            1,
            false,
            u32::from(bc1_mode.as_raw()),
            0,
            false,
            false,
        ),
        destination: DStorageRequestDestinationXbox {
            destination: dst_inflight.as_mut_ptr() as *mut c_void,
        },
        destination_size: dst_inflight.len() as u32,
        source: DStorageRequestSourceXbox {
            source: bc1_src.as_ptr() as *const c_void,
        },
        source_size: bc1_src.len() as u32,
        intermediate_size: 0,
        cancellation_tag: 0,
        name: std::ptr::null(),
    };
    // SAFETY: live objects and buffers.
    unsafe {
        queue_enqueue_request_xbox(queue, &req_inflight);
        queue_enqueue_status(queue, status, slot);
        set_bcpack_tables(None);
        queue_submit(queue);
        wait_status_complete(status, slot);
        assert_eq!(status_get_hresult(status, slot), S_OK);
    }
    assert_eq!(&dst_inflight, bc1_exp);

    let snap = dstorage_telemetry_snapshot();
    assert_eq!(snap.bcpack_completed[BcPackMode::Bc1.as_raw() as usize], 3);
    for mode in [
        BcPackMode::Bc3,
        BcPackMode::Bc4,
        BcPackMode::Bc5,
        BcPackMode::Bc6h,
        BcPackMode::Bc7,
    ] {
        let idx = mode.as_raw() as usize;
        assert_eq!(snap.bcpack_completed[idx], 2, "{mode:?}");
        assert_eq!(snap.bcpack_failed[idx], 0, "{mode:?}");
        assert_eq!(snap.bcpack_missing_tables[idx], 0, "{mode:?}");
    }

    // SAFETY: live test objects and physical page.
    unsafe {
        assert_eq!(queue_release(queue), 0);
        assert_eq!(status_release(status), 0);
        assert_eq!(
            crate::gamecore::win64_xmem_free_physical_pages(1, dst_pfn.as_ptr()),
            1
        );
    }
}

#[test]
fn queue_xbox_bcpack_fail_closed_cases_leave_destination_untouched() {
    use crate::bcpack::tests_modes::encode_chunk_from_lanes;

    let _guard = lock_and_reset_telemetry_for_test();
    let _tables_guard = BcPackTablesGuard;
    let (table_set, fixtures) = build_synthetic_bcpack_fixture();
    let BcPackFixtureCase {
        src: bc1_src,
        expected: bc1_exp,
        ..
    } = &fixtures[0];

    // Partial BC1 stream that references history slot 0 (which is None in `table_set`).
    let mut hist_lanes = vec![vec![0u8; 1]; 12];
    hist_lanes[0][0] = 2; // folded dist 1 -> history[0]
    let bc1_hist_src = encode_chunk_from_lanes(BcPackMode::Bc1, &hist_lanes);

    let mut corrupt_src = bc1_src.clone();
    corrupt_src[0] ^= 0xFF;

    let mut queue: *mut c_void = std::ptr::null_mut();
    unsafe {
        create_queue_impl(
            QueueFlavor::Xbox,
            DStorageQueueDesc {
                source_type: DSTORAGE_REQUEST_SOURCE_MEMORY,
                ..DStorageQueueDesc::default()
            },
            0,
            &mut queue,
        );
    }
    let status = make_test_status_array(12);

    // First submit with no tables installed: BC1 missing tables.
    let mut dst_missing = vec![0xCCu8; bc1_exp.len()];
    let req_missing = DStorageRequestXbox {
        options: DStorageRequestOptionsXbox::new(1, false, 1, 0, false, false),
        destination: DStorageRequestDestinationXbox {
            destination: dst_missing.as_mut_ptr() as *mut c_void,
        },
        destination_size: dst_missing.len() as u32,
        source: DStorageRequestSourceXbox {
            source: bc1_src.as_ptr() as *const c_void,
        },
        source_size: bc1_src.len() as u32,
        intermediate_size: 0,
        cancellation_tag: 0,
        name: std::ptr::null(),
    };
    // SAFETY: live queue, status, and buffers.
    unsafe {
        queue_enqueue_request_xbox(queue, &req_missing);
        queue_enqueue_status(queue, status, 0);
        queue_submit(queue);
        wait_status_complete(status, 0);
        assert_eq!(status_get_hresult(status, 0), E_NOTIMPL);
    }
    assert!(dst_missing.iter().all(|&b| b == 0xCC));

    // Now install tables and submit remaining fail-closed cases.
    set_bcpack_tables(Some(Arc::new(table_set)));
    let cases: Vec<(DStorageRequestOptionsXbox, &[u8], usize, i32, &str)> = vec![
        // Partial table missing referenced history slot -> E_NOTIMPL.
        (
            DStorageRequestOptionsXbox::new(1, false, 1, 0, false, false),
            &bc1_hist_src,
            8,
            E_NOTIMPL,
            "missing_history",
        ),
        // Corrupt stream -> E_FAIL.
        (
            DStorageRequestOptionsXbox::new(1, false, 1, 0, false, false),
            &corrupt_src,
            8,
            E_FAIL,
            "corrupt",
        ),
        // Wrong output size (16 instead of 8) -> E_FAIL.
        (
            DStorageRequestOptionsXbox::new(1, false, 1, 0, false, false),
            bc1_src,
            16,
            E_FAIL,
            "wrong_size",
        ),
        // Unsupported Bc2 -> E_INVALIDARG.
        (
            DStorageRequestOptionsXbox::new(1, false, 2, 0, false, false),
            bc1_src,
            16,
            E_INVALIDARG,
            "bc2",
        ),
        // Unknown mode 8 -> E_INVALIDARG.
        (
            DStorageRequestOptionsXbox::new(1, false, 8, 0, false, false),
            bc1_src,
            16,
            E_INVALIDARG,
            "unknown_mode",
        ),
        // Combined zlib + bcpack -> E_INVALIDARG.
        (
            DStorageRequestOptionsXbox::new(1, true, 1, 0, false, false),
            bc1_src,
            8,
            E_INVALIDARG,
            "zlib_bcpack",
        ),
        // Combined swizzle + bcpack -> E_INVALIDARG.
        (
            DStorageRequestOptionsXbox::new(1, false, 1, 3, false, false),
            bc1_src,
            8,
            E_INVALIDARG,
            "swizzle_bcpack",
        ),
    ];

    for (i, (opts, src, dst_len, expected_hr, label)) in cases.iter().enumerate() {
        let mut dst = vec![0xCCu8; *dst_len];
        let req = DStorageRequestXbox {
            options: *opts,
            destination: DStorageRequestDestinationXbox {
                destination: dst.as_mut_ptr() as *mut c_void,
            },
            destination_size: *dst_len as u32,
            source: DStorageRequestSourceXbox {
                source: src.as_ptr() as *const c_void,
            },
            source_size: src.len() as u32,
            intermediate_size: 0,
            cancellation_tag: 0,
            name: std::ptr::null(),
        };
        let slot = (i + 1) as u32;
        // SAFETY: live queue, status, and buffers.
        unsafe {
            queue_enqueue_request_xbox(queue, &req);
            queue_enqueue_status(queue, status, slot);
            queue_submit(queue);
            wait_status_complete(status, slot);
            assert_eq!(status_get_hresult(status, slot), *expected_hr, "{label}");
        }
        assert!(
            dst.iter().all(|&b| b == 0xCC),
            "{label} mutated destination on error"
        );
    }

    let snap = dstorage_telemetry_snapshot();
    assert_eq!(snap.bcpack_completed[1], 0);
    assert_eq!(snap.bcpack_missing_tables[1], 2); // no tables + missing history
    assert_eq!(snap.bcpack_failed[1], 4); // corrupt + wrong_size + zlib + swizzle
    assert_eq!(snap.bcpack_failed[2], 1); // Bc2
    assert_eq!(snap.bcpack_failed[8], 1); // unknown mode

    // SAFETY: live test objects.
    unsafe {
        assert_eq!(queue_release(queue), 0);
        assert_eq!(status_release(status), 0);
    }
}

#[test]
fn distinct_dst_tracker_respects_cap_and_saturation() {
    let mut tracker = DistinctDstTracker::with_cap(3);
    assert!(!tracker.record(10));
    assert!(!tracker.record(20));
    assert!(!tracker.record(30));
    assert_eq!(tracker.count_and_saturated(), (3, false));

    // Repeated keys at cap must not falsely mark saturated.
    assert!(!tracker.record(10));
    assert!(!tracker.record(30));
    assert_eq!(tracker.count_and_saturated(), (3, false));

    // First distinct key beyond cap saturates and is not inserted.
    assert!(tracker.record(40));
    assert_eq!(tracker.count_and_saturated(), (3, true));

    // Subsequent keys stay saturated without growing the set.
    assert!(tracker.record(50));
    assert_eq!(tracker.count_and_saturated(), (3, true));
}

#[test]
fn queue_submit_parallel_segments_preserve_outputs_barriers_and_first_failure() {
    use std::io::Write;

    let _guard = lock_and_reset_telemetry_for_test();
    let _tables_guard = BcPackTablesGuard;
    let (table_set, fixtures) = build_synthetic_bcpack_fixture();
    set_bcpack_tables(Some(Arc::new(table_set)));

    // Prepare temporary VFS file for file-source requests (uncompressed + zlib).
    static PARALLEL_DIR_SEQ: AtomicU64 = AtomicU64::new(1);
    let temp_dir = std::env::temp_dir().join(format!(
        "nyxia-dstorage-parallel-{}-{}",
        std::process::id(),
        PARALLEL_DIR_SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = std::fs::remove_dir_all(&temp_dir);
    std::fs::create_dir_all(&temp_dir).unwrap();

    let file_plain: Vec<u8> = (0..16_384).map(|i| (i * 31 + 7) as u8).collect();
    let mut zlib_enc = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
    let zlib_plain: Vec<u8> = (0..32_768).map(|i| ((i / 16) ^ (i * 3)) as u8).collect();
    zlib_enc.write_all(&zlib_plain).unwrap();
    let zlib_compressed = zlib_enc.finish().unwrap();

    let mut file_blob = Vec::with_capacity(file_plain.len() + zlib_compressed.len());
    file_blob.extend_from_slice(&file_plain);
    file_blob.extend_from_slice(&zlib_compressed);
    std::fs::write(temp_dir.join("bundle.bin"), &file_blob).unwrap();

    let vfs: Arc<dyn TitleVfs> = Arc::new(nyxia_vfs::LooseDirVfs::open(&temp_dir).unwrap());
    let ctx = KernelContext::new(
        Arc::clone(&vfs),
        Arc::from(nyxia_os::default_memory()),
        Arc::from(nyxia_os::default_clock()),
    );
    let _kguard = KernelContext::enter(&ctx);

    let file_handle = vfs.open("bundle.bin").unwrap();
    let file_ptr = Box::into_raw(Box::new(DStorageFileObject {
        lp_vtbl: dstorage_file_vtbl(),
        refcount: AtomicU32::new(1),
        vfs: Arc::clone(&vfs),
        handle: file_handle,
        file_size: file_blob.len() as u64,
        closed: AtomicBool::new(false),
    })) as *mut c_void;

    // Allocate physical pages for physical-destination zlib & BCPack requests.
    let mut num_pages = 2u64;
    let mut pfns = [0u64; 2];
    assert_eq!(
        unsafe {
            crate::gamecore::win64_xmem_allocate_physical_pages(
                0,
                &mut num_pages,
                pfns.as_mut_ptr(),
            )
        },
        1
    );
    let pfn0_arr = [pfns[0] as usize];
    let pfn1_arr = [pfns[1] as usize];

    let queue_ptr = make_test_queue(QueueFlavor::Xbox1);
    let status_ptr = make_test_status_array(4);

    let ev0 = ctx.create_event(true, false);
    let ev1 = ctx.create_event(true, false);
    let (fence0, fence0_log) = make_mock_fence(&MOCK_FENCE_VTBL, S_OK, None);
    let (fence1, fence1_log) = make_mock_fence(&MOCK_FENCE_VTBL, S_OK, None);

    // Segment 0: 8 mixed OK requests (file plain, mem plain, file zlib virt, mem zlib virt,
    // mem zlib phys, bcpack bc1 virt, bcpack bc3 phys, repeated smaller zlib to test scratch reuse).
    let mem_plain: Vec<u8> = (0..4096).map(|i| (i * 17 + 3) as u8).collect();
    let mut dst_file_plain = vec![0xEEu8; file_plain.len()];
    let mut dst_mem_plain = vec![0xEEu8; mem_plain.len()];
    let mut dst_file_zlib = vec![0xEEu8; zlib_plain.len()];
    let mut dst_mem_zlib = vec![0xEEu8; zlib_plain.len()];
    let mut small_enc = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
    let small_plain: Vec<u8> = (0..512).map(|i| (i ^ 0x5A) as u8).collect();
    small_enc.write_all(&small_plain).unwrap();
    let small_compressed = small_enc.finish().unwrap();
    let mut dst_small_zlib = vec![0xEEu8; small_plain.len()];

    let BcPackFixtureCase {
        mode: bc1_mode,
        src: bc1_src,
        expected: bc1_exp,
    } = &fixtures[0];
    let BcPackFixtureCase {
        mode: bc3_mode,
        src: bc3_src,
        expected: bc3_exp,
    } = &fixtures[1];
    let mut dst_bc1_virt = vec![0xCCu8; bc1_exp.len()];

    // Segment 1: 1 OK + 2 failing requests (distinct tags/HRESULTs) -> verifies deterministic
    // original-index `first_failure` recording even when executed in parallel.
    let mut dst_seg1_ok = vec![0xDDu8; mem_plain.len()];
    let mut dst_fail_a = vec![0xCCu8; 16];
    let mut dst_fail_b = vec![0xCCu8; 16];
    let bad_zlib = [0x78u8, 0x9Cu8, 0xFF, 0xFF, 0xFF, 0xFF];

    // Segment 2: 2 OK requests after the failing segment -> verifies `batch_hr` reset at Status[1]!
    let mut dst_seg2_a = vec![0xBBu8; mem_plain.len()];
    let mut dst_seg2_b = vec![0xBBu8; small_plain.len()];

    unsafe {
        // Segment 0
        queue_enqueue_request_xbox(
            queue_ptr,
            &DStorageRequestXbox {
                options: DStorageRequestOptionsXbox::new(0, false, 0, 0, false, false),
                destination: DStorageRequestDestinationXbox {
                    destination: dst_file_plain.as_mut_ptr() as *mut c_void,
                },
                destination_size: dst_file_plain.len() as u32,
                source: DStorageRequestSourceXbox {
                    file: DStorageRequestSourceFileXbox {
                        file: file_ptr,
                        file_offset: 0,
                    },
                },
                source_size: file_plain.len() as u32,
                intermediate_size: 0,
                cancellation_tag: 0x100,
                name: std::ptr::null(),
            },
        );
        queue_enqueue_request_xbox(
            queue_ptr,
            &DStorageRequestXbox {
                options: DStorageRequestOptionsXbox::new(1, false, 0, 0, false, false),
                destination: DStorageRequestDestinationXbox {
                    destination: dst_mem_plain.as_mut_ptr() as *mut c_void,
                },
                destination_size: dst_mem_plain.len() as u32,
                source: DStorageRequestSourceXbox {
                    source: mem_plain.as_ptr() as *const c_void,
                },
                source_size: mem_plain.len() as u32,
                intermediate_size: 0,
                cancellation_tag: 0x101,
                name: std::ptr::null(),
            },
        );
        queue_enqueue_request_xbox(
            queue_ptr,
            &DStorageRequestXbox {
                options: DStorageRequestOptionsXbox::new(0, true, 0, 0, false, false),
                destination: DStorageRequestDestinationXbox {
                    destination: dst_file_zlib.as_mut_ptr() as *mut c_void,
                },
                destination_size: dst_file_zlib.len() as u32,
                source: DStorageRequestSourceXbox {
                    file: DStorageRequestSourceFileXbox {
                        file: file_ptr,
                        file_offset: file_plain.len() as u64,
                    },
                },
                source_size: zlib_compressed.len() as u32,
                intermediate_size: 0,
                cancellation_tag: 0x102,
                name: std::ptr::null(),
            },
        );
        queue_enqueue_request_xbox(
            queue_ptr,
            &DStorageRequestXbox {
                options: DStorageRequestOptionsXbox::new(1, true, 0, 0, false, false),
                destination: DStorageRequestDestinationXbox {
                    destination: dst_mem_zlib.as_mut_ptr() as *mut c_void,
                },
                destination_size: dst_mem_zlib.len() as u32,
                source: DStorageRequestSourceXbox {
                    source: zlib_compressed.as_ptr() as *const c_void,
                },
                source_size: zlib_compressed.len() as u32,
                intermediate_size: 0,
                cancellation_tag: 0x103,
                name: std::ptr::null(),
            },
        );
        queue_enqueue_request_xbox(
            queue_ptr,
            &DStorageRequestXbox {
                options: DStorageRequestOptionsXbox::new(1, true, 0, 0, true, false),
                destination: DStorageRequestDestinationXbox {
                    pages: DStorageRequestDestinationPagesXbox {
                        destination_page_array: pfn0_arr.as_ptr(),
                        destination_page_offset: 0,
                    },
                },
                destination_size: zlib_plain.len() as u32,
                source: DStorageRequestSourceXbox {
                    source: zlib_compressed.as_ptr() as *const c_void,
                },
                source_size: zlib_compressed.len() as u32,
                intermediate_size: 0,
                cancellation_tag: 0x104,
                name: std::ptr::null(),
            },
        );
        queue_enqueue_request_xbox(
            queue_ptr,
            &DStorageRequestXbox {
                options: DStorageRequestOptionsXbox::new(
                    1,
                    false,
                    u32::from(bc1_mode.as_raw()),
                    0,
                    false,
                    false,
                ),
                destination: DStorageRequestDestinationXbox {
                    destination: dst_bc1_virt.as_mut_ptr() as *mut c_void,
                },
                destination_size: dst_bc1_virt.len() as u32,
                source: DStorageRequestSourceXbox {
                    source: bc1_src.as_ptr() as *const c_void,
                },
                source_size: bc1_src.len() as u32,
                intermediate_size: 0,
                cancellation_tag: 0x105,
                name: std::ptr::null(),
            },
        );
        queue_enqueue_request_xbox(
            queue_ptr,
            &DStorageRequestXbox {
                options: DStorageRequestOptionsXbox::new(
                    1,
                    false,
                    u32::from(bc3_mode.as_raw()),
                    0,
                    true,
                    false,
                ),
                destination: DStorageRequestDestinationXbox {
                    pages: DStorageRequestDestinationPagesXbox {
                        destination_page_array: pfn1_arr.as_ptr(),
                        destination_page_offset: 0,
                    },
                },
                destination_size: bc3_exp.len() as u32,
                source: DStorageRequestSourceXbox {
                    source: bc3_src.as_ptr() as *const c_void,
                },
                source_size: bc3_src.len() as u32,
                intermediate_size: 0,
                cancellation_tag: 0x106,
                name: std::ptr::null(),
            },
        );
        queue_enqueue_request_xbox(
            queue_ptr,
            &DStorageRequestXbox {
                options: DStorageRequestOptionsXbox::new(1, true, 0, 0, false, false),
                destination: DStorageRequestDestinationXbox {
                    destination: dst_small_zlib.as_mut_ptr() as *mut c_void,
                },
                destination_size: dst_small_zlib.len() as u32,
                source: DStorageRequestSourceXbox {
                    source: small_compressed.as_ptr() as *const c_void,
                },
                source_size: small_compressed.len() as u32,
                intermediate_size: 0,
                cancellation_tag: 0x107,
                name: std::ptr::null(),
            },
        );
        queue_enqueue_status(queue_ptr, status_ptr, 0);
        queue_enqueue_set_event(queue_ptr, ev0 as usize as *mut c_void);
        queue_enqueue_signal(queue_ptr, fence0, 11);

        // Segment 1 (failure A is index 1 -> E_INVALIDARG / tag 0x201; failure B is index 2 -> E_FAIL / tag 0x202)
        queue_enqueue_request_xbox(
            queue_ptr,
            &DStorageRequestXbox {
                options: DStorageRequestOptionsXbox::new(1, false, 0, 0, false, false),
                destination: DStorageRequestDestinationXbox {
                    destination: dst_seg1_ok.as_mut_ptr() as *mut c_void,
                },
                destination_size: dst_seg1_ok.len() as u32,
                source: DStorageRequestSourceXbox {
                    source: mem_plain.as_ptr() as *const c_void,
                },
                source_size: mem_plain.len() as u32,
                intermediate_size: 0,
                cancellation_tag: 0x200,
                name: std::ptr::null(),
            },
        );
        queue_enqueue_request_xbox(
            queue_ptr,
            &DStorageRequestXbox {
                // src_len > dst_len without compression -> E_INVALIDARG
                options: DStorageRequestOptionsXbox::new(1, false, 0, 0, false, false),
                destination: DStorageRequestDestinationXbox {
                    destination: dst_fail_a.as_mut_ptr() as *mut c_void,
                },
                destination_size: 16,
                source: DStorageRequestSourceXbox {
                    source: mem_plain.as_ptr() as *const c_void,
                },
                source_size: 64,
                intermediate_size: 0,
                cancellation_tag: 0x201,
                name: std::ptr::null(),
            },
        );
        queue_enqueue_request_xbox(
            queue_ptr,
            &DStorageRequestXbox {
                // corrupt zlib -> E_FAIL
                options: DStorageRequestOptionsXbox::new(1, true, 0, 0, false, false),
                destination: DStorageRequestDestinationXbox {
                    destination: dst_fail_b.as_mut_ptr() as *mut c_void,
                },
                destination_size: 16,
                source: DStorageRequestSourceXbox {
                    source: bad_zlib.as_ptr() as *const c_void,
                },
                source_size: bad_zlib.len() as u32,
                intermediate_size: 0,
                cancellation_tag: 0x202,
                name: std::ptr::null(),
            },
        );
        queue_enqueue_status(queue_ptr, status_ptr, 1);
        queue_enqueue_set_event(queue_ptr, ev1 as usize as *mut c_void);
        queue_enqueue_signal(queue_ptr, fence1, 22);

        // Segment 2 (all OK after status[1] resets batch_hr)
        queue_enqueue_request_xbox(
            queue_ptr,
            &DStorageRequestXbox {
                options: DStorageRequestOptionsXbox::new(1, false, 0, 0, false, false),
                destination: DStorageRequestDestinationXbox {
                    destination: dst_seg2_a.as_mut_ptr() as *mut c_void,
                },
                destination_size: dst_seg2_a.len() as u32,
                source: DStorageRequestSourceXbox {
                    source: mem_plain.as_ptr() as *const c_void,
                },
                source_size: mem_plain.len() as u32,
                intermediate_size: 0,
                cancellation_tag: 0x300,
                name: std::ptr::null(),
            },
        );
        queue_enqueue_request_xbox(
            queue_ptr,
            &DStorageRequestXbox {
                options: DStorageRequestOptionsXbox::new(1, true, 0, 0, false, false),
                destination: DStorageRequestDestinationXbox {
                    destination: dst_seg2_b.as_mut_ptr() as *mut c_void,
                },
                destination_size: dst_seg2_b.len() as u32,
                source: DStorageRequestSourceXbox {
                    source: small_compressed.as_ptr() as *const c_void,
                },
                source_size: small_compressed.len() as u32,
                intermediate_size: 0,
                cancellation_tag: 0x301,
                name: std::ptr::null(),
            },
        );
        queue_enqueue_status(queue_ptr, status_ptr, 2);

        queue_submit(queue_ptr);
        wait_status_complete(status_ptr, 2);
        wait_queue_idle(queue_ptr);

        assert!(status_is_complete(status_ptr, 0));
        assert_eq!(status_get_hresult(status_ptr, 0), S_OK);
        assert!(status_is_complete(status_ptr, 1));
        assert_eq!(status_get_hresult(status_ptr, 1), E_INVALIDARG);
        assert!(status_is_complete(status_ptr, 2));
        assert_eq!(status_get_hresult(status_ptr, 2), S_OK);
    }

    // Verify exact bit-for-bit outputs across all segments.
    assert_eq!(dst_file_plain, file_plain);
    assert_eq!(dst_mem_plain, mem_plain);
    assert_eq!(dst_file_zlib, zlib_plain);
    assert_eq!(dst_mem_zlib, zlib_plain);
    assert_eq!(dst_small_zlib, small_plain);
    assert_eq!(&dst_bc1_virt, bc1_exp);
    assert_eq!(dst_seg1_ok, mem_plain);
    assert!(dst_fail_a.iter().all(|&b| b == 0xCC));
    assert!(dst_fail_b.iter().all(|&b| b == 0xCC));
    assert_eq!(dst_seg2_a, mem_plain);
    assert_eq!(dst_seg2_b, small_plain);

    let mut phys_zlib = vec![0u8; zlib_plain.len()];
    read_physical_pages(&[pfns[0]], 0, &mut phys_zlib).unwrap();
    assert_eq!(phys_zlib, zlib_plain);
    let mut phys_bc3 = vec![0u8; bc3_exp.len()];
    read_physical_pages(&[pfns[1]], 0, &mut phys_bc3).unwrap();
    assert_eq!(&phys_bc3, bc3_exp);

    // Verify first_failure reflects original index order (0x201 / E_INVALIDARG).
    let mut rec = DStorageErrorRecord::default();
    unsafe { queue_retrieve_error_record(queue_ptr, &mut rec) };
    assert_eq!(rec.failure_count, 2);
    assert_eq!(rec.first_failure_hresult, E_INVALIDARG);
    assert_eq!(rec.failed_request_tag, 0x201);

    // Verify barrier events and fences were signaled.
    assert_eq!(
        ctx.wait_for_single_object(ev0, 0),
        crate::kernel::WAIT_OBJECT_0
    );
    assert_eq!(
        ctx.wait_for_single_object(ev1, 0),
        crate::kernel::WAIT_OBJECT_0
    );
    assert_eq!(fence0_log.signals(), vec![11]);
    assert_eq!(fence1_log.signals(), vec![22]);

    let snap = dstorage_telemetry_snapshot();
    assert_eq!(snap.status_completed_ok, 2);
    assert_eq!(snap.status_completed_err, 1);
    assert_eq!(snap.event_signaled, 2);
    assert_eq!(snap.signal_signaled, 2);

    let _ = ctx.close_handle(ev0);
    let _ = ctx.close_handle(ev1);
    unsafe {
        assert_eq!(queue_release(queue_ptr), 0);
        assert_eq!(status_release(status_ptr), 0);
        assert_eq!(mock_fence_release(fence0), 0);
        assert_eq!(mock_fence_release(fence1), 0);
        assert_eq!(file_release(file_ptr), 0);
        assert_eq!(
            crate::gamecore::win64_xmem_free_physical_pages(2, pfns.as_ptr()),
            1
        );
    }
    let _ = std::fs::remove_dir_all(&temp_dir);
}

#[test]
fn dstorage_query_interface_validates_file_status_and_queue_flavors() {
    // Verify canonical GUID formatting of every new public IID constant.
    unsafe {
        assert_eq!(
            format_riid(IID_IDSTORAGE_FILE.as_ptr()),
            "{5DE95E7B-955A-4868-A73C-243B29F4B8DA}"
        );
        assert_eq!(
            format_riid(IID_IDSTORAGE_STATUS_ARRAY.as_ptr()),
            "{82397587-7CD5-453B-A02E-31379BD64656}"
        );
        assert_eq!(
            format_riid(IID_IDSTORAGE_QUEUE.as_ptr()),
            "{CFDBD83F-9E06-4FDA-8EA5-69042137F49B}"
        );
        assert_eq!(
            format_riid(IID_IDSTORAGE_QUEUE_X.as_ptr()),
            "{A3F6649A-8C2C-4B3A-8B6E-10186A04B9BC}"
        );
        assert_eq!(
            format_riid(IID_IDSTORAGE_QUEUE_X1.as_ptr()),
            "{3C02CB0C-C050-4195-99A1-A1CE94BA33C5}"
        );
        assert_eq!(
            format_riid(IID_IDSTORAGE_QUEUE_X2.as_ptr()),
            "{3AF5C948-6297-426C-BFFC-8F18959FB87B}"
        );
    }

    // Helper checking accept, reject, null riid, null this, null ppv, and refcount invariants.
    unsafe fn assert_qi_contract(
        obj: *mut c_void,
        qi: nyxia_guest_fn_ptr!(
            unsafe extern "win64" fn(*mut c_void, *const u8, *mut *mut c_void) -> i32
        ),
        release: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32),
        accepted: &[[u8; 16]],
        rejected: &[[u8; 16]],
    ) {
        for iid in accepted {
            let mut out: *mut c_void = std::ptr::null_mut();
            assert_eq!(unsafe { qi(obj, iid.as_ptr(), &mut out) }, S_OK);
            assert_eq!(out, obj);
            assert_eq!(unsafe { release(out) }, 1);
        }
        for iid in rejected {
            let mut out: *mut c_void = obj;
            assert_eq!(unsafe { qi(obj, iid.as_ptr(), &mut out) }, E_NOINTERFACE);
            assert!(out.is_null(), "*ppv must be zeroed on E_NOINTERFACE");
        }
        let mut out_null_riid: *mut c_void = obj;
        assert_eq!(
            unsafe { qi(obj, std::ptr::null(), &mut out_null_riid) },
            E_POINTER
        );
        assert!(out_null_riid.is_null(), "*ppv must be zeroed on null riid");

        assert_eq!(
            unsafe { qi(obj, IID_IUNKNOWN.as_ptr(), std::ptr::null_mut()) },
            E_POINTER
        );
        let mut out_null_this: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                qi(
                    std::ptr::null_mut(),
                    IID_IUNKNOWN.as_ptr(),
                    &mut out_null_this,
                )
            },
            E_INVALIDARG
        );
        // Final release must drop refcount 1 -> 0 (no leaked refs on rejected/null calls).
        assert_eq!(unsafe { release(obj) }, 0);
    }

    // 1. IDStorageFile
    let (_ctx, temp_dir, file_ptr) = make_test_kernel_and_file("qi-file", b"abcd");
    unsafe {
        assert_qi_contract(
            file_ptr,
            file_query_interface,
            file_release,
            &[IID_IUNKNOWN, IID_IDSTORAGE_FILE],
            &[
                IID_IDSTORAGE_STATUS_ARRAY,
                IID_IDSTORAGE_QUEUE,
                IID_IDSTORAGE_FACTORY,
                [0x55u8; 16],
            ],
        );
    }
    let _ = std::fs::remove_dir_all(&temp_dir);

    // 2. IDStorageStatusArray
    let status_ptr = make_test_status_array(4);
    unsafe {
        assert_qi_contract(
            status_ptr,
            status_query_interface,
            status_release,
            &[IID_IUNKNOWN, IID_IDSTORAGE_STATUS_ARRAY],
            &[
                IID_IDSTORAGE_FILE,
                IID_IDSTORAGE_QUEUE,
                IID_IDSTORAGE_QUEUE_X,
                [0x66u8; 16],
            ],
        );
    }

    // 3. IDStorageQueue (Windows flavor)
    let win_queue = make_test_queue(QueueFlavor::Windows);
    unsafe {
        assert_qi_contract(
            win_queue,
            queue_query_interface,
            queue_release,
            &[IID_IUNKNOWN, IID_IDSTORAGE_QUEUE],
            &[
                IID_IDSTORAGE_QUEUE_X,
                IID_IDSTORAGE_QUEUE_X1,
                IID_IDSTORAGE_QUEUE_X2,
                IID_IDSTORAGE_FILE,
                [0x77u8; 16],
            ],
        );
    }

    // 4. IDStorageQueue (Xbox and Xbox1 flavors: both install the X2 vtable)
    for flavor in [QueueFlavor::Xbox, QueueFlavor::Xbox1] {
        let xbox_queue = make_test_queue(flavor);
        unsafe {
            assert_qi_contract(
                xbox_queue,
                queue_query_interface,
                queue_release,
                &[
                    IID_IUNKNOWN,
                    IID_IDSTORAGE_QUEUE_X,
                    IID_IDSTORAGE_QUEUE_X1,
                    IID_IDSTORAGE_QUEUE_X2,
                ],
                &[
                    IID_IDSTORAGE_QUEUE,
                    IID_IDSTORAGE_FILE,
                    IID_IDSTORAGE_STATUS_ARRAY,
                    [0x88u8; 16],
                ],
            );
        }
    }
}

#[test]
fn partition_into_waves_orders_overlaps_and_physical_while_keeping_disjoint_parallel() {
    let src = [0xAAu8; 64];
    let mut buf = [0u8; 128];
    let base = buf.as_mut_ptr();
    let make_xbox_mem = |dst_off: usize, dst_len: u32, src_ptr: *const u8, src_len: u32| {
        SegmentRequest::Xbox(dummy_mem_req(
            DStorageRequestOptionsXbox::new(1, false, 0, 0, false, false),
            unsafe { base.add(dst_off) } as *mut c_void,
            dst_len,
            src_ptr as *const c_void,
            src_len,
        ))
    };

    // 1. Disjoint virtual destinations sharing a read-only source -> all in wave 0.
    let disjoint = vec![
        make_xbox_mem(0, 16, src.as_ptr(), 16),
        make_xbox_mem(16, 16, src.as_ptr(), 16),
        make_xbox_mem(32, 16, src.as_ptr(), 16),
    ];
    let waves = partition_into_waves(disjoint);
    assert_eq!(waves.len(), 1);
    let idxs: Vec<usize> = waves[0].iter().map(|(i, _)| *i).collect();
    assert_eq!(idxs, vec![0, 1, 2]);

    // 2. Overlapping chain [0..16], [8..24], [16..32] plus disjoint [64..80].
    //    Wave 0: {0, 3}, Wave 1: {1}, Wave 2: {2}.
    let overlapping = vec![
        make_xbox_mem(0, 16, src.as_ptr(), 16),
        make_xbox_mem(8, 16, src.as_ptr(), 16),
        make_xbox_mem(16, 16, src.as_ptr(), 16),
        make_xbox_mem(64, 16, src.as_ptr(), 16),
    ];
    let waves = partition_into_waves(overlapping);
    assert_eq!(waves.len(), 3);
    assert_eq!(
        waves[0].iter().map(|(i, _)| *i).collect::<Vec<_>>(),
        vec![0, 3]
    );
    assert_eq!(
        waves[1].iter().map(|(i, _)| *i).collect::<Vec<_>>(),
        vec![1]
    );
    assert_eq!(
        waves[2].iter().map(|(i, _)| *i).collect::<Vec<_>>(),
        vec![2]
    );

    // 3. RAW (req 0 writes [0..16], req 1 reads [0..16] -> [64..80]) and
    //    WAR (req 2 writes [0..16]) serialize into waves 0, 1, 2.
    let raw_war = vec![
        make_xbox_mem(0, 16, src.as_ptr(), 16),
        make_xbox_mem(64, 16, base as *const u8, 16),
        make_xbox_mem(0, 16, src.as_ptr(), 16),
    ];
    let waves = partition_into_waves(raw_war);
    assert_eq!(waves.len(), 3);
    assert_eq!(waves[0][0].0, 0);
    assert_eq!(waves[1][0].0, 1);
    assert_eq!(waves[2][0].0, 2);

    // 4. Physical-page destination conflicts conservatively with both prior and subsequent.
    let phys_req = SegmentRequest::Xbox(QueuedRequestXbox {
        req: DStorageRequestXbox {
            options: DStorageRequestOptionsXbox::new(1, false, 0, 0, true, false),
            destination: DStorageRequestDestinationXbox {
                pages: DStorageRequestDestinationPagesXbox {
                    destination_page_array: std::ptr::null(),
                    destination_page_offset: 0,
                },
            },
            destination_size: 16,
            source: DStorageRequestSourceXbox {
                source: src.as_ptr() as *const c_void,
            },
            source_size: 16,
            intermediate_size: 0,
            cancellation_tag: 0,
            name: std::ptr::null(),
        },
        dst_pages: Some(vec![0]),
        dst_page_offset: 0,
        src_pages: None,
        src_page_offset: 0,
        enqueue_error: None,
        bcpack_tables: None,
        pages_refreshed: false,
        _file_ref: None,
    });
    let with_phys = vec![
        make_xbox_mem(0, 16, src.as_ptr(), 16),
        phys_req,
        make_xbox_mem(32, 16, src.as_ptr(), 16),
    ];
    let waves = partition_into_waves(with_phys);
    assert_eq!(waves.len(), 3);
    assert_eq!(waves[0][0].0, 0);
    assert_eq!(waves[1][0].0, 1);
    assert_eq!(waves[2][0].0, 2);
}

#[test]
fn queue_submit_overlapping_destinations_deterministic_and_disjoint_run_parallel() {
    let _tlock = lock_and_reset_telemetry_for_test();
    use std::time::Duration;

    struct ConcurrencyProbeVfs {
        inner: Arc<dyn TitleVfs>,
        state: Mutex<(usize, usize)>, // (in_flight, peak)
        cv: Condvar,
        target_parallel: usize,
    }

    impl TitleVfs for ConcurrencyProbeVfs {
        fn open(&self, path: &str) -> nyxia_vfs::VfsResult<VfsFileHandle> {
            self.inner.open(path)
        }
        fn read_at(
            &self,
            handle: &VfsFileHandle,
            offset: u64,
            buf: &mut [u8],
        ) -> nyxia_vfs::VfsResult<usize> {
            {
                let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                st.0 += 1;
                if st.0 > st.1 {
                    st.1 = st.0;
                }
                self.cv.notify_all();
                let deadline = std::time::Instant::now() + Duration::from_secs(2);
                while st.1 < self.target_parallel {
                    let now = std::time::Instant::now();
                    if now >= deadline {
                        break;
                    }
                    let (guard, _) = self
                        .cv
                        .wait_timeout(st, deadline - now)
                        .unwrap_or_else(|e| e.into_inner());
                    st = guard;
                }
            }
            let res = self.inner.read_at(handle, offset, buf);
            {
                let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                st.0 = st.0.saturating_sub(1);
            }
            res
        }
        fn stat(&self, path: &str) -> nyxia_vfs::VfsResult<nyxia_vfs::VfsMetadata> {
            self.inner.stat(path)
        }
        fn read_dir(&self, path: &str) -> nyxia_vfs::VfsResult<Vec<nyxia_vfs::VfsDirEntry>> {
            self.inner.read_dir(path)
        }
        fn verify(&self) -> nyxia_vfs::VfsResult<nyxia_vfs::VerifyReport> {
            self.inner.verify()
        }
    }

    // Part A: Prove 2 disjoint file-source requests in one segment run concurrently.
    static PROBE_SEQ: AtomicU64 = AtomicU64::new(1);
    let temp_dir = std::env::temp_dir().join(format!(
        "nyxia-dstorage-overlap-{}-{}",
        std::process::id(),
        PROBE_SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = std::fs::remove_dir_all(&temp_dir);
    std::fs::create_dir_all(&temp_dir).unwrap();
    let file_data = [0x3Cu8; 64];
    std::fs::write(temp_dir.join("probe.bin"), file_data).unwrap();
    let inner_vfs: Arc<dyn TitleVfs> = Arc::new(nyxia_vfs::LooseDirVfs::open(&temp_dir).unwrap());
    let probe_vfs = Arc::new(ConcurrencyProbeVfs {
        inner: inner_vfs,
        state: Mutex::new((0, 0)),
        cv: Condvar::new(),
        target_parallel: 2,
    });
    let handle = probe_vfs.open("probe.bin").unwrap();
    let file_ptr = Box::into_raw(Box::new(DStorageFileObject {
        lp_vtbl: dstorage_file_vtbl(),
        refcount: AtomicU32::new(1),
        vfs: Arc::clone(&probe_vfs) as Arc<dyn TitleVfs>,
        handle,
        file_size: file_data.len() as u64,
        closed: AtomicBool::new(false),
    })) as *mut c_void;

    let queue_parallel = make_test_queue(QueueFlavor::Xbox);
    let mut dst_a = [0u8; 32];
    let mut dst_b = [0u8; 32];
    let req_a = DStorageRequestXbox {
        options: DStorageRequestOptionsXbox::new(0, false, 0, 0, false, false),
        destination: DStorageRequestDestinationXbox {
            destination: dst_a.as_mut_ptr() as *mut c_void,
        },
        destination_size: 32,
        source: DStorageRequestSourceXbox {
            file: DStorageRequestSourceFileXbox {
                file: file_ptr,
                file_offset: 0,
            },
        },
        source_size: 32,
        intermediate_size: 0,
        cancellation_tag: 1,
        name: std::ptr::null(),
    };
    let req_b = DStorageRequestXbox {
        destination: DStorageRequestDestinationXbox {
            destination: dst_b.as_mut_ptr() as *mut c_void,
        },
        source: DStorageRequestSourceXbox {
            file: DStorageRequestSourceFileXbox {
                file: file_ptr,
                file_offset: 32,
            },
        },
        cancellation_tag: 2,
        ..req_a
    };
    unsafe {
        queue_enqueue_request_xbox(queue_parallel, &req_a);
        queue_enqueue_request_xbox(queue_parallel, &req_b);
        queue_submit(queue_parallel);
        assert_eq!(queue_release(queue_parallel), 0);
        assert_eq!(file_release(file_ptr), 0);
    }
    assert_eq!(dst_a, [0x3Cu8; 32]);
    assert_eq!(dst_b, [0x3Cu8; 32]);
    let peak = probe_vfs.state.lock().unwrap().1;
    assert!(
        peak >= 2,
        "disjoint requests in one segment must run in parallel (peak={peak})"
    );
    let _ = std::fs::remove_dir_all(&temp_dir);

    // Part B: Overlapping virtual destinations in one segment -> later request wins
    // deterministically across repeated iterations on both Windows and Xbox queues.
    let pat1 = [0x11u8; 24];
    let pat2 = [0x22u8; 24];
    let pat3 = [0x33u8; 24];
    let pat4 = [0x44u8; 16];
    let pat_disjoint = [0x99u8; 16];
    // Expected final bytes for `shared[0..40]`:
    //   req0 writes [0..24] = 0x11
    //   req1 writes [8..32] = 0x22
    //   req2 writes [16..40] = 0x33
    //   req3 writes [0..16] = 0x44  (overwrites [0..8] from req0 and [8..16] from req1)
    // Result: [0..16] = 0x44, [16..40] = 0x33.
    let mut expected = [0u8; 40];
    expected[0..16].fill(0x44);
    expected[16..40].fill(0x33);

    for flavor in [QueueFlavor::Windows, QueueFlavor::Xbox] {
        let queue = make_test_queue(flavor);
        for _ in 0..32 {
            let mut shared = [0u8; 40];
            let mut raw_copy = [0u8; 16];
            let mut disjoint_dst = [0u8; 16];
            unsafe {
                match flavor {
                    QueueFlavor::Windows => {
                        let mk = |dst: *mut u8, src: *const u8, len: u32| DStorageRequest {
                            options: DStorageRequestOptions::new(
                                DSTORAGE_REQUEST_SOURCE_MEMORY,
                                DSTORAGE_REQUEST_DESTINATION_MEMORY,
                                0,
                            ),
                            source: DStorageSource {
                                memory: DStorageSourceMemory {
                                    source: src as *const c_void,
                                    size: len,
                                },
                            },
                            destination: DStorageDestination {
                                memory: DStorageDestinationMemory {
                                    buffer: dst as *mut c_void,
                                    size: len,
                                },
                            },
                            uncompressed_size: len,
                            cancellation_tag: 0,
                            name: std::ptr::null(),
                        };
                        let r0 = mk(shared.as_mut_ptr(), pat1.as_ptr(), 24);
                        let r1 = mk(shared.as_mut_ptr().add(8), pat2.as_ptr(), 24);
                        let r2 = mk(shared.as_mut_ptr().add(16), pat3.as_ptr(), 24);
                        let r3 = mk(shared.as_mut_ptr(), pat4.as_ptr(), 16);
                        // RAW: reads shared[12..28] after r2 & r3 complete -> [0x44; 4] + [0x33; 12]
                        let r4 = mk(raw_copy.as_mut_ptr(), shared.as_ptr().add(12), 16);
                        let r5 = mk(disjoint_dst.as_mut_ptr(), pat_disjoint.as_ptr(), 16);
                        for r in [&r0, &r1, &r2, &r3, &r4, &r5] {
                            queue_enqueue_request(queue, r);
                        }
                    }
                    QueueFlavor::Xbox | QueueFlavor::Xbox1 => {
                        let mk = |dst: *mut u8, src: *const u8, len: u32| DStorageRequestXbox {
                            options: DStorageRequestOptionsXbox::new(1, false, 0, 0, false, false),
                            destination: DStorageRequestDestinationXbox {
                                destination: dst as *mut c_void,
                            },
                            destination_size: len,
                            source: DStorageRequestSourceXbox {
                                source: src as *const c_void,
                            },
                            source_size: len,
                            intermediate_size: 0,
                            cancellation_tag: 0,
                            name: std::ptr::null(),
                        };
                        let r0 = mk(shared.as_mut_ptr(), pat1.as_ptr(), 24);
                        let r1 = mk(shared.as_mut_ptr().add(8), pat2.as_ptr(), 24);
                        let r2 = mk(shared.as_mut_ptr().add(16), pat3.as_ptr(), 24);
                        let r3 = mk(shared.as_mut_ptr(), pat4.as_ptr(), 16);
                        let r4 = mk(raw_copy.as_mut_ptr(), shared.as_ptr().add(12), 16);
                        let r5 = mk(disjoint_dst.as_mut_ptr(), pat_disjoint.as_ptr(), 16);
                        for r in [&r0, &r1, &r2, &r3, &r4, &r5] {
                            queue_enqueue_request_xbox(queue, r);
                        }
                    }
                }
                queue_submit(queue);
                wait_queue_idle(queue);
            }
            assert_eq!(shared, expected);
            assert_eq!(&raw_copy[0..4], &[0x44u8; 4]);
            assert_eq!(&raw_copy[4..16], &[0x33u8; 12]);
            assert_eq!(disjoint_dst, pat_disjoint);
        }
        unsafe {
            assert_eq!(queue_release(queue), 0);
        }
    }
}

#[test]
fn guest_virtual_pinning_fails_cleanly_for_unmapped_readonly_and_bad_source() {
    use std::io::Write;

    let _tlock = lock_and_reset_telemetry_for_test();
    let _tables_guard = BcPackTablesGuard;
    let (table_set, fixtures) = build_synthetic_bcpack_fixture();
    set_bcpack_tables(Some(Arc::new(table_set)));

    let (ctx, temp_dir, file_ptr) = make_test_kernel_and_file("pinning", b"PINNED_GUEST_IO!");
    let _kguard = KernelContext::enter(&ctx);

    let page_size = 4096usize;
    // Guest RW destination (committed).
    let rw_dst = ctx.virtual_alloc(
        0,
        page_size,
        crate::kernel::MEM_RESERVE | crate::kernel::MEM_COMMIT,
        crate::kernel::PAGE_READWRITE,
    );
    assert_ne!(rw_dst, 0);
    // Guest RO page (seeded first, then switched to PAGE_READONLY).
    let ro_page = ctx.virtual_alloc(
        0,
        page_size,
        crate::kernel::MEM_RESERVE | crate::kernel::MEM_COMMIT,
        crate::kernel::PAGE_READWRITE,
    );
    assert_ne!(ro_page, 0);
    unsafe {
        std::slice::from_raw_parts_mut(ro_page as *mut u8, 16).copy_from_slice(b"READONLY_SOURCE!");
    }
    ctx.virtual_protect(ro_page, page_size, crate::kernel::PAGE_READONLY)
        .expect("protect RO");
    // Guest reserved-only (uncommitted) page.
    let reserved_only = ctx.virtual_alloc(
        0,
        page_size,
        crate::kernel::MEM_RESERVE,
        crate::kernel::PAGE_READWRITE,
    );
    assert_ne!(reserved_only, 0);
    // Guest PAGE_NOACCESS committed page.
    let noaccess_page = ctx.virtual_alloc(
        0,
        page_size,
        crate::kernel::MEM_RESERVE | crate::kernel::MEM_COMMIT,
        crate::kernel::PAGE_NOACCESS,
    );
    assert_ne!(noaccess_page, 0);
    // Guest allocated then released (unmapped) address.
    let released_addr = ctx.virtual_alloc(
        0,
        page_size,
        crate::kernel::MEM_RESERVE | crate::kernel::MEM_COMMIT,
        crate::kernel::PAGE_READWRITE,
    );
    assert_ne!(released_addr, 0);
    assert!(ctx.virtual_free(released_addr, 0, crate::kernel::MEM_RELEASE));

    let mut z_enc = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
    z_enc.write_all(b"ZLIB_PIN_TEST_OK").unwrap();
    let z_bytes = z_enc.finish().unwrap();

    let BcPackFixtureCase {
        mode: bc1_mode,
        src: bc1_src,
        expected: bc1_exp,
    } = &fixtures[0];

    // 1. Windows queue: valid RW dst + RO src succeeds; reserved, RO dst, released dst,
    //    and reserved/noaccess/released src all fail cleanly via status HRESULT.
    let win_q = make_test_queue(QueueFlavor::Windows);
    let win_st = make_test_status_array(8);
    let mk_win_mem = |dst: usize, src: usize, len: u32, tag: u64| DStorageRequest {
        options: DStorageRequestOptions::new(
            DSTORAGE_REQUEST_SOURCE_MEMORY,
            DSTORAGE_REQUEST_DESTINATION_MEMORY,
            0,
        ),
        source: DStorageSource {
            memory: DStorageSourceMemory {
                source: src as *const c_void,
                size: len,
            },
        },
        destination: DStorageDestination {
            memory: DStorageDestinationMemory {
                buffer: dst as *mut c_void,
                size: len,
            },
        },
        uncompressed_size: len,
        cancellation_tag: tag,
        name: std::ptr::null(),
    };
    unsafe {
        // Slot 0: valid RO guest src -> RW guest dst (S_OK).
        queue_enqueue_request(win_q, &mk_win_mem(rw_dst, ro_page, 16, 1));
        queue_enqueue_status(win_q, win_st, 0);
        // Slot 1: reserved-only uncommitted dst -> E_INVALIDARG.
        queue_enqueue_request(win_q, &mk_win_mem(reserved_only, ro_page, 16, 2));
        queue_enqueue_status(win_q, win_st, 1);
        // Slot 2: read-only dst -> E_INVALIDARG.
        queue_enqueue_request(win_q, &mk_win_mem(ro_page, rw_dst, 16, 3));
        queue_enqueue_status(win_q, win_st, 2);
        // Slot 3: released/unmapped dst -> E_INVALIDARG (no crash).
        queue_enqueue_request(win_q, &mk_win_mem(released_addr, ro_page, 16, 4));
        queue_enqueue_status(win_q, win_st, 3);
        // Slot 4: reserved-only uncommitted src -> E_INVALIDARG.
        queue_enqueue_request(win_q, &mk_win_mem(rw_dst, reserved_only, 16, 5));
        queue_enqueue_status(win_q, win_st, 4);
        // Slot 5: PAGE_NOACCESS src -> E_INVALIDARG.
        queue_enqueue_request(win_q, &mk_win_mem(rw_dst, noaccess_page, 16, 6));
        queue_enqueue_status(win_q, win_st, 5);
        // Slot 6: released/unmapped src -> E_INVALIDARG (no crash).
        queue_enqueue_request(win_q, &mk_win_mem(rw_dst, released_addr, 16, 7));
        queue_enqueue_status(win_q, win_st, 6);
        // Slot 7: file source -> RO dst -> E_INVALIDARG.
        let win_file_ro = DStorageRequest {
            options: DStorageRequestOptions::new(
                DSTORAGE_REQUEST_SOURCE_FILE,
                DSTORAGE_REQUEST_DESTINATION_MEMORY,
                0,
            ),
            source: DStorageSource {
                file: DStorageSourceFile {
                    source: file_ptr,
                    offset: 0,
                    size: 16,
                },
            },
            destination: DStorageDestination {
                memory: DStorageDestinationMemory {
                    buffer: ro_page as *mut c_void,
                    size: 16,
                },
            },
            uncompressed_size: 16,
            cancellation_tag: 8,
            name: std::ptr::null(),
        };
        queue_enqueue_request(win_q, &win_file_ro);
        queue_enqueue_status(win_q, win_st, 7);

        queue_submit(win_q);

        assert_eq!(status_get_hresult(win_st, 0), S_OK);
        for slot in 1..8 {
            assert_eq!(
                status_get_hresult(win_st, slot),
                E_INVALIDARG,
                "Windows slot {slot} must fail cleanly with E_INVALIDARG"
            );
        }
        assert_eq!(
            std::slice::from_raw_parts(rw_dst as *const u8, 16),
            b"READONLY_SOURCE!"
        );
        assert_eq!(
            std::slice::from_raw_parts(ro_page as *const u8, 16),
            b"READONLY_SOURCE!"
        );
        let mut rec = DStorageErrorRecord::default();
        queue_retrieve_error_record(win_q, &mut rec);
        assert_eq!(rec.failure_count, 7);
        assert_eq!(rec.first_failure_hresult, E_INVALIDARG);
        assert_eq!(rec.failed_request_tag, 2);

        assert_eq!(queue_release(win_q), 0);
        assert_eq!(status_release(win_st), 0);
    }

    // 2. Xbox queue: covers uncompressed, zlib, and BCPack virtual dst & mem src pinning.
    let xbox_q = make_test_queue(QueueFlavor::Xbox);
    let xbox_st = make_test_status_array(9);
    let mk_xbox = |opts: DStorageRequestOptionsXbox,
                   dst: usize,
                   dst_len: u32,
                   src: usize,
                   src_len: u32,
                   tag: u64| DStorageRequestXbox {
        options: opts,
        destination: DStorageRequestDestinationXbox {
            destination: dst as *mut c_void,
        },
        destination_size: dst_len,
        source: DStorageRequestSourceXbox {
            source: src as *const c_void,
        },
        source_size: src_len,
        intermediate_size: 0,
        cancellation_tag: tag,
        name: std::ptr::null(),
    };
    let opts_mem = DStorageRequestOptionsXbox::new(1, false, 0, 0, false, false);
    let opts_zlib = DStorageRequestOptionsXbox::new(1, true, 0, 0, false, false);
    let opts_bc1 =
        DStorageRequestOptionsXbox::new(1, false, u32::from(bc1_mode.as_raw()), 0, false, false);
    unsafe {
        // Slot 0: valid zlib -> RW guest dst -> S_OK.
        queue_enqueue_request_xbox(
            xbox_q,
            &mk_xbox(
                opts_zlib,
                rw_dst,
                16,
                z_bytes.as_ptr() as usize,
                z_bytes.len() as u32,
                10,
            ),
        );
        queue_enqueue_status(xbox_q, xbox_st, 0);
        // Slot 1: valid BCPack BC1 -> RW guest dst + 64 -> S_OK.
        queue_enqueue_request_xbox(
            xbox_q,
            &mk_xbox(
                opts_bc1,
                rw_dst + 64,
                bc1_exp.len() as u32,
                bc1_src.as_ptr() as usize,
                bc1_src.len() as u32,
                11,
            ),
        );
        queue_enqueue_status(xbox_q, xbox_st, 1);
        // Slot 2: uncompressed reserved-only dst -> E_INVALIDARG.
        queue_enqueue_request_xbox(
            xbox_q,
            &mk_xbox(opts_mem, reserved_only, 16, ro_page, 16, 12),
        );
        queue_enqueue_status(xbox_q, xbox_st, 2);
        // Slot 3: uncompressed RO dst -> E_INVALIDARG.
        queue_enqueue_request_xbox(xbox_q, &mk_xbox(opts_mem, ro_page, 16, rw_dst, 16, 13));
        queue_enqueue_status(xbox_q, xbox_st, 3);
        // Slot 4: uncompressed released/unmapped dst -> E_INVALIDARG.
        queue_enqueue_request_xbox(
            xbox_q,
            &mk_xbox(opts_mem, released_addr, 16, ro_page, 16, 14),
        );
        queue_enqueue_status(xbox_q, xbox_st, 4);
        // Slot 5: uncompressed PAGE_NOACCESS src -> E_INVALIDARG.
        queue_enqueue_request_xbox(
            xbox_q,
            &mk_xbox(opts_mem, rw_dst, 16, noaccess_page, 16, 15),
        );
        queue_enqueue_status(xbox_q, xbox_st, 5);
        // Slot 6: zlib PAGE_NOACCESS src -> E_INVALIDARG.
        queue_enqueue_request_xbox(
            xbox_q,
            &mk_xbox(opts_zlib, rw_dst, 16, noaccess_page, 16, 16),
        );
        queue_enqueue_status(xbox_q, xbox_st, 6);
        // Slot 7: BCPack RO dst -> E_INVALIDARG.
        queue_enqueue_request_xbox(
            xbox_q,
            &mk_xbox(
                opts_bc1,
                ro_page,
                bc1_exp.len() as u32,
                bc1_src.as_ptr() as usize,
                bc1_src.len() as u32,
                17,
            ),
        );
        queue_enqueue_status(xbox_q, xbox_st, 7);
        // Slot 8: BCPack released/unmapped src -> E_INVALIDARG.
        queue_enqueue_request_xbox(
            xbox_q,
            &mk_xbox(
                opts_bc1,
                rw_dst + 128,
                bc1_exp.len() as u32,
                released_addr,
                bc1_src.len() as u32,
                18,
            ),
        );
        queue_enqueue_status(xbox_q, xbox_st, 8);

        queue_submit(xbox_q);
        wait_status_complete(xbox_st, 8);
        wait_queue_idle(xbox_q);

        assert_eq!(status_get_hresult(xbox_st, 0), S_OK);
        assert_eq!(status_get_hresult(xbox_st, 1), S_OK);
        for slot in 2..9 {
            assert_eq!(
                status_get_hresult(xbox_st, slot),
                E_INVALIDARG,
                "Xbox slot {slot} must fail cleanly with E_INVALIDARG"
            );
        }
        assert_eq!(
            std::slice::from_raw_parts(rw_dst as *const u8, 16),
            b"ZLIB_PIN_TEST_OK"
        );
        assert_eq!(
            std::slice::from_raw_parts((rw_dst + 64) as *const u8, bc1_exp.len()),
            bc1_exp.as_slice()
        );
        assert_eq!(
            std::slice::from_raw_parts(ro_page as *const u8, 16),
            b"READONLY_SOURCE!"
        );

        assert_eq!(queue_release(xbox_q), 0);
        assert_eq!(status_release(xbox_st), 0);
        assert_eq!(file_release(file_ptr), 0);
    }

    assert!(ctx.virtual_free(rw_dst, 0, crate::kernel::MEM_RELEASE));
    assert!(ctx.virtual_free(ro_page, 0, crate::kernel::MEM_RELEASE));
    assert!(ctx.virtual_free(reserved_only, 0, crate::kernel::MEM_RELEASE));
    assert!(ctx.virtual_free(noaccess_page, 0, crate::kernel::MEM_RELEASE));
    let _ = std::fs::remove_dir_all(&temp_dir);
}

#[test]
fn worker_pool_reuses_threads_across_multi_segment_submits_and_handles_reentrancy() {
    let _tlock = lock_and_reset_telemetry_for_test();
    let (ctx, temp_dir, file_ptr) = make_test_kernel_and_file("pool-reuse", b"POOL_REUSE_DATA!");
    let _kguard = KernelContext::enter(&ctx);

    let queue = make_test_queue(QueueFlavor::Xbox);
    let status = make_test_status_array(4);
    let ev = ctx.create_event(true, false);
    let (fence, fence_log) = make_mock_fence(&MOCK_FENCE_VTBL, S_OK, None);

    let run_multi_segment = |round: u64| {
        let mut seg0_a = [0u8; 16];
        let mut seg0_b = [0u8; 16];
        let mut seg1_a = [0u8; 16];
        let mut seg1_b = [0u8; 16];
        let src_mem = [(round as u8).wrapping_add(1); 16];

        let mk_file = |dst: &mut [u8]| DStorageRequestXbox {
            options: DStorageRequestOptionsXbox::new(0, false, 0, 0, false, false),
            destination: DStorageRequestDestinationXbox {
                destination: dst.as_mut_ptr() as *mut c_void,
            },
            destination_size: dst.len() as u32,
            source: DStorageRequestSourceXbox {
                file: DStorageRequestSourceFileXbox {
                    file: file_ptr,
                    file_offset: 0,
                },
            },
            source_size: 16,
            intermediate_size: 0,
            cancellation_tag: round * 10,
            name: std::ptr::null(),
        };
        let mk_mem = |dst: &mut [u8]| DStorageRequestXbox {
            options: DStorageRequestOptionsXbox::new(1, false, 0, 0, false, false),
            destination: DStorageRequestDestinationXbox {
                destination: dst.as_mut_ptr() as *mut c_void,
            },
            destination_size: dst.len() as u32,
            source: DStorageRequestSourceXbox {
                source: src_mem.as_ptr() as *const c_void,
            },
            source_size: 16,
            intermediate_size: 0,
            cancellation_tag: round * 10 + 1,
            name: std::ptr::null(),
        };

        let _ = ctx.reset_event(ev);
        unsafe {
            queue_enqueue_request_xbox(queue, &mk_file(&mut seg0_a));
            queue_enqueue_request_xbox(queue, &mk_file(&mut seg0_b));
            queue_enqueue_status(queue, status, 0);
            queue_enqueue_signal(queue, fence, round * 2 + 1);
            queue_enqueue_request_xbox(queue, &mk_mem(&mut seg1_a));
            queue_enqueue_request_xbox(queue, &mk_mem(&mut seg1_b));
            queue_enqueue_set_event(queue, ev as usize as *mut c_void);
            queue_enqueue_status(queue, status, 1);
            queue_enqueue_signal(queue, fence, round * 2 + 2);
            queue_submit(queue);
            wait_queue_idle(queue);

            assert!(status_is_complete(status, 0));
            assert_eq!(status_get_hresult(status, 0), S_OK);
            assert!(status_is_complete(status, 1));
            assert_eq!(status_get_hresult(status, 1), S_OK);
        }
        assert_eq!(&seg0_a, b"POOL_REUSE_DATA!");
        assert_eq!(&seg0_b, b"POOL_REUSE_DATA!");
        assert_eq!(seg1_a, src_mem);
        assert_eq!(seg1_b, src_mem);
        assert_eq!(
            ctx.wait_for_single_object(ev, 0),
            crate::kernel::WAIT_OBJECT_0
        );
    };

    // Warmup round spawns the bounded pool lazily.
    run_multi_segment(0);
    let pool = dstorage_worker_pool();
    let spawned_after_warmup = pool.spawned_worker_count();
    assert!(
        (2..=MAX_SUBMIT_WORKERS).contains(&spawned_after_warmup),
        "expected 2..={MAX_SUBMIT_WORKERS} workers, got {spawned_after_warmup}"
    );

    // 20 repeated multi-segment submits reuse the existing pool threads without unbounded growth.
    for round in 1..=20 {
        run_multi_segment(round);
    }
    let spawned_after_rounds = pool.spawned_worker_count();
    let total_spawned = pool.total_workers_spawned();
    assert!(
        spawned_after_rounds <= MAX_SUBMIT_WORKERS,
        "pool exceeded MAX_SUBMIT_WORKERS: {spawned_after_rounds}"
    );
    assert!(
        total_spawned <= MAX_SUBMIT_WORKERS,
        "pool spawned {total_spawned} cumulative threads across 42 segments (expected <= {MAX_SUBMIT_WORKERS})"
    );
    assert_eq!(
        fence_log.signals(),
        (1u64..=42).collect::<Vec<_>>(),
        "all 42 barrier fence signals must fire in exact submission order"
    );

    // Verify re-entrancy guard: simulating a nested Submit on a pool worker executes inline
    // instead of deadlocking on the bounded pool.
    struct ReentrancyGuard(bool);
    impl Drop for ReentrancyGuard {
        fn drop(&mut self) {
            IN_DSTORAGE_POOL_WORKER.with(|f| f.set(self.0));
        }
    }
    let prev_flag = IN_DSTORAGE_POOL_WORKER.with(|f| f.replace(true));
    let _reentry = ReentrancyGuard(prev_flag);
    let src_inline = [0x7Bu8; 16];
    let mut dst_inline_a = [0u8; 16];
    let mut dst_inline_b = [0u8; 16];
    let outcomes = execute_request_segment(
        vec![
            SegmentRequest::Xbox(dummy_mem_req(
                DStorageRequestOptionsXbox::new(1, false, 0, 0, false, false),
                dst_inline_a.as_mut_ptr() as *mut c_void,
                16,
                src_inline.as_ptr() as *const c_void,
                16,
            )),
            SegmentRequest::Xbox(dummy_mem_req(
                DStorageRequestOptionsXbox::new(1, false, 0, 0, false, false),
                dst_inline_b.as_mut_ptr() as *mut c_void,
                16,
                src_inline.as_ptr() as *const c_void,
                16,
            )),
        ],
        Some(&ctx),
    );
    drop(_reentry);
    assert_eq!(outcomes.len(), 2);
    assert_eq!(dst_inline_a, src_inline);
    assert_eq!(dst_inline_b, src_inline);

    let _ = ctx.close_handle(ev);
    unsafe {
        assert_eq!(queue_release(queue), 0);
        assert_eq!(status_release(status), 0);
        assert_eq!(mock_fence_release(fence), 0);
        assert_eq!(file_release(file_ptr), 0);
    }
    let _ = std::fs::remove_dir_all(&temp_dir);
}

#[test]
fn dstorage_phase_timers_record_delta_and_reset() {
    let timers = DStoragePhaseTimers::new();
    assert_eq!(timers.snapshot(), DStoragePhaseTimersSnapshot::default());

    // Sub-microsecond nanosecond samples accumulate without losing precision when summed.
    timers.record_submit_segment_ns(700);
    timers.record_submit_segment_ns(600);
    timers.record_submit_segment_ns(12_000);
    timers.record_decompress_ns(DStorageDecompressKind::Zlib, 4_500);
    timers.record_decompress_ns(DStorageDecompressKind::Zlib, 9_500);
    timers.record_decompress_ns(DStorageDecompressKind::BcPack, 30_000);
    timers.record_queue_depth(3);
    timers.record_queue_depth(11);
    timers.record_queue_depth(5);
    timers.record_submit_to_completion_ns(50_000);
    timers.record_submit_to_completion_ns(20_000);

    let snap1 = timers.snapshot();
    assert_eq!(snap1.submit_segment.count, 3);
    assert_eq!(snap1.submit_segment.total_us, 13);
    assert_eq!(snap1.submit_segment.max_us, 12);
    assert_eq!(snap1.decompress_zlib.count, 2);
    assert_eq!(snap1.decompress_zlib.total_us, 14);
    assert_eq!(snap1.decompress_zlib.max_us, 9);
    assert_eq!(snap1.decompress_bcpack.count, 1);
    assert_eq!(snap1.decompress_bcpack.total_us, 30);
    assert_eq!(snap1.decompress_bcpack.max_us, 30);
    assert_eq!(snap1.peak_queue_depth, 11);
    assert_eq!(snap1.submit_to_completion.count, 2);
    assert_eq!(snap1.submit_to_completion.total_us, 70);
    assert_eq!(snap1.submit_to_completion.max_us, 50);

    // Record more samples and verify delta calculation (including peak high-water behavior).
    timers.record_submit_segment_ns(5_000);
    timers.record_decompress_ns(DStorageDecompressKind::Zlib, 40_000);
    timers.record_queue_depth(8);
    timers.record_submit_to_completion_ns(100_000);

    let snap2 = timers.snapshot();
    let delta = snap2.saturating_sub(snap1);
    assert_eq!(delta.submit_segment.count, 1);
    assert_eq!(delta.submit_segment.total_us, 5);
    assert_eq!(delta.submit_segment.max_us, 0);
    assert_eq!(delta.decompress_zlib.count, 1);
    assert_eq!(delta.decompress_zlib.total_us, 40);
    assert_eq!(delta.decompress_zlib.max_us, 40);
    assert_eq!(delta.decompress_bcpack.count, 0);
    assert_eq!(delta.peak_queue_depth, 0);
    assert_eq!(delta.submit_to_completion.count, 1);
    assert_eq!(delta.submit_to_completion.total_us, 100);
    assert_eq!(delta.submit_to_completion.max_us, 100);

    // Higher peak depth surfaces in delta.
    timers.record_queue_depth(19);
    let delta_peak = timers.snapshot().saturating_sub(snap2);
    assert_eq!(delta_peak.peak_queue_depth, 19);

    // Repeat session in the same process resets high-water marks via `begin_session()` so a
    // smaller session-2 max_us / peak_queue_depth is still reported accurately (not 0).
    let session2_base = timers.begin_session();
    timers.record_submit_segment_ns(4_000);
    timers.record_decompress_ns(DStorageDecompressKind::Zlib, 7_000);
    timers.record_queue_depth(2);
    timers.record_submit_to_completion_ns(15_000);
    let session2_delta = timers.snapshot().saturating_sub(session2_base);
    assert_eq!(session2_delta.submit_segment.count, 1);
    assert_eq!(session2_delta.submit_segment.total_us, 4);
    assert_eq!(session2_delta.submit_segment.max_us, 4);
    assert_eq!(session2_delta.decompress_zlib.count, 1);
    assert_eq!(session2_delta.decompress_zlib.max_us, 7);
    assert_eq!(session2_delta.peak_queue_depth, 2);
    assert_eq!(session2_delta.submit_to_completion.count, 1);
    assert_eq!(session2_delta.submit_to_completion.max_us, 15);

    // Reset zeroes every timer and peak depth.
    timers.reset();
    assert_eq!(timers.snapshot(), DStoragePhaseTimersSnapshot::default());
}

#[test]
fn dstorage_queue_submit_records_global_phase_timers() {
    let _tlock = lock_and_reset_telemetry_for_test();
    use flate2::Compression;
    use flate2::write::ZlibEncoder;
    use std::io::Write;

    let payload: Vec<u8> = (0..2048).map(|i| (i % 251) as u8).collect();
    let mut enc = ZlibEncoder::new(Vec::new(), Compression::fast());
    enc.write_all(&payload).unwrap();
    let compressed = enc.finish().unwrap();
    let mut dst_a = vec![0u8; payload.len()];
    let mut dst_b = vec![0u8; payload.len()];

    let q_desc = DStorageQueueDesc {
        source_type: 1,
        capacity: 16,
        priority: 0,
        name: std::ptr::null(),
        device: std::ptr::null_mut(),
    };
    let mut queue: *mut c_void = std::ptr::null_mut();
    unsafe {
        create_queue_impl(QueueFlavor::Xbox, q_desc, 0, &mut queue);
    }
    let status = make_test_status_array(2);

    let req_a = DStorageRequestXbox {
        options: DStorageRequestOptionsXbox::new(1, true, 0, 0, false, false),
        destination: DStorageRequestDestinationXbox {
            destination: dst_a.as_mut_ptr() as *mut c_void,
        },
        destination_size: dst_a.len() as u32,
        source: DStorageRequestSourceXbox {
            source: compressed.as_ptr() as *const c_void,
        },
        source_size: compressed.len() as u32,
        intermediate_size: 0,
        cancellation_tag: 1,
        name: std::ptr::null(),
    };
    let req_b = DStorageRequestXbox {
        options: DStorageRequestOptionsXbox::new(1, false, 0, 0, false, false),
        destination: DStorageRequestDestinationXbox {
            destination: dst_b.as_mut_ptr() as *mut c_void,
        },
        destination_size: dst_b.len() as u32,
        source: DStorageRequestSourceXbox {
            source: payload.as_ptr() as *const c_void,
        },
        source_size: payload.len() as u32,
        intermediate_size: 0,
        cancellation_tag: 2,
        name: std::ptr::null(),
    };

    let before_empty = begin_dstorage_phase_timers_session();
    unsafe {
        // Barrier-only Submit (zero requests) must NOT record a submit_to_completion sample.
        queue_enqueue_status(queue, status, 1);
        queue_submit(queue);
        wait_status_complete(status, 1);
        wait_queue_idle(queue);
    }
    assert!(unsafe { status_is_complete(status, 1) });
    let empty_delta = dstorage_phase_timers_snapshot().saturating_sub(before_empty);
    assert_eq!(empty_delta.submit_segment.count, 0);
    assert_eq!(empty_delta.submit_to_completion.count, 0);
    assert_eq!(empty_delta.peak_queue_depth, 1);

    let before = begin_dstorage_phase_timers_session();
    let (fence, fence_log) = make_mock_fence(&MOCK_FENCE_VTBL, S_OK, None);
    unsafe {
        queue_enqueue_request_xbox(queue, &req_a);
        queue_enqueue_request_xbox(queue, &req_b);
        // Enqueue TWO completion barriers in one Submit; submit_to_completion must increment once.
        queue_enqueue_status(queue, status, 0);
        queue_enqueue_signal(queue, fence, 7);
        queue_submit(queue);
        wait_queue_idle(queue);
    }

    assert_eq!(dst_a, payload);
    assert_eq!(dst_b, payload);
    assert!(unsafe { status_is_complete(status, 0) });
    assert_eq!(fence_log.signals(), vec![7]);

    let after = dstorage_phase_timers_snapshot();
    let delta = after.saturating_sub(before);
    assert_eq!(delta.submit_segment.count, 1);
    assert_eq!(delta.decompress_zlib.count, 1);
    assert_eq!(delta.submit_to_completion.count, 1);
    assert_eq!(delta.peak_queue_depth, 4);

    unsafe {
        assert_eq!(queue_release(queue), 0);
        assert_eq!(status_release(status), 0);
        assert_eq!(mock_fence_release(fence), 0);
    }
}

/// Gated synthetic VFS that blocks `read_at` on a condition variable so tests can
/// deterministically observe in-flight asynchronous `IDStorageQueueX::Submit()` execution.
struct GatedVfs {
    inner: Arc<dyn TitleVfs>,
    temp_dir: std::path::PathBuf,
    file_size: u64,
    state: Mutex<(bool, usize)>, // (released, active_readers)
    cv: Condvar,
}

impl Drop for GatedVfs {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.temp_dir);
    }
}

impl GatedVfs {
    fn new(data: Vec<u8>) -> Arc<Self> {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let temp_dir = std::env::temp_dir().join(format!(
            "nyxia-hle-dstorage-gated-{}-{id}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&temp_dir);
        std::fs::create_dir_all(&temp_dir).unwrap();
        std::fs::write(temp_dir.join("gated.bin"), &data).unwrap();
        let inner: Arc<dyn TitleVfs> = Arc::new(nyxia_vfs::LooseDirVfs::open(&temp_dir).unwrap());
        Arc::new(Self {
            inner,
            temp_dir,
            file_size: data.len() as u64,
            state: Mutex::new((false, 0)),
            cv: Condvar::new(),
        })
    }

    fn wait_until_reading(&self, min_readers: usize) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while st.1 < min_readers {
            let rem = deadline.saturating_duration_since(std::time::Instant::now());
            assert!(!rem.is_zero(), "timed out waiting for async VFS reader");
            let (guard, _) = self
                .cv
                .wait_timeout(st, rem)
                .unwrap_or_else(|e| e.into_inner());
            st = guard;
        }
    }

    fn release_gate(&self) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.0 = true;
        self.cv.notify_all();
    }
}

impl TitleVfs for GatedVfs {
    fn open(&self, path: &str) -> nyxia_vfs::VfsResult<VfsFileHandle> {
        self.inner.open(path)
    }

    fn read_at(
        &self,
        handle: &VfsFileHandle,
        offset: u64,
        buf: &mut [u8],
    ) -> nyxia_vfs::VfsResult<usize> {
        {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.1 += 1;
            self.cv.notify_all();
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            while !st.0 {
                let rem = deadline.saturating_duration_since(std::time::Instant::now());
                if rem.is_zero() {
                    break;
                }
                let (guard, _) = self
                    .cv
                    .wait_timeout(st, rem)
                    .unwrap_or_else(|e| e.into_inner());
                st = guard;
            }
            st.1 -= 1;
            self.cv.notify_all();
        }
        self.inner.read_at(handle, offset, buf)
    }

    fn stat(&self, path: &str) -> nyxia_vfs::VfsResult<nyxia_vfs::VfsMetadata> {
        self.inner.stat(path)
    }

    fn read_dir(&self, path: &str) -> nyxia_vfs::VfsResult<Vec<nyxia_vfs::VfsDirEntry>> {
        self.inner.read_dir(path)
    }

    fn verify(&self) -> nyxia_vfs::VfsResult<nyxia_vfs::VerifyReport> {
        self.inner.verify()
    }
}

fn make_gated_file(vfs: &Arc<GatedVfs>) -> *mut c_void {
    let handle = vfs.open("gated.bin").unwrap();
    Box::into_raw(Box::new(DStorageFileObject {
        lp_vtbl: dstorage_file_vtbl(),
        refcount: AtomicU32::new(1),
        vfs: Arc::clone(vfs) as Arc<dyn TitleVfs>,
        handle,
        file_size: vfs.file_size,
        closed: AtomicBool::new(false),
    })) as *mut c_void
}

fn make_test_kernel_for_vfs(vfs: Arc<dyn TitleVfs>) -> Arc<KernelContext> {
    let mem: Arc<dyn nyxia_os::HostMemory> = Arc::from(nyxia_os::default_memory());
    let clock: Arc<dyn nyxia_os::HostClock> = Arc::from(nyxia_os::default_clock());
    KernelContext::new(vfs, mem, clock)
}

#[test]
fn xbox_async_submit_returns_promptly_and_signals_status_and_event_on_completion() {
    let _tlock = lock_and_reset_telemetry_for_test();
    let payload: Vec<u8> = (0..128).map(|i| (i as u8).wrapping_mul(7)).collect();
    let gated = GatedVfs::new(payload.clone());
    let ctx = make_test_kernel_for_vfs(Arc::clone(&gated) as Arc<dyn TitleVfs>);
    let _kguard = KernelContext::enter(&ctx);

    let file_ptr = make_gated_file(&gated);
    let queue_ptr = make_test_queue(QueueFlavor::Xbox);
    let status_ptr = make_test_status_array(2);
    let ev = ctx.create_event(true, false);

    let mut dst = vec![0u8; payload.len()];
    let req = DStorageRequestXbox {
        options: DStorageRequestOptionsXbox::new(0, false, 0, 0, false, false),
        destination: DStorageRequestDestinationXbox {
            destination: dst.as_mut_ptr() as *mut c_void,
        },
        destination_size: dst.len() as u32,
        source: DStorageRequestSourceXbox {
            file: DStorageRequestSourceFileXbox {
                file: file_ptr,
                file_offset: 0,
            },
        },
        source_size: dst.len() as u32,
        intermediate_size: 0,
        cancellation_tag: 0xA1,
        name: std::ptr::null(),
    };

    let submit_started = std::time::Instant::now();
    // SAFETY: live test objects and buffers.
    unsafe {
        queue_enqueue_request_xbox(queue_ptr, &req);
        queue_enqueue_status(queue_ptr, status_ptr, 0);
        queue_enqueue_set_event(queue_ptr, ev as usize as *mut c_void);
        queue_submit(queue_ptr);
    }
    // `Submit()` must return immediately without waiting for the blocked VFS read (5s gate)!
    assert!(
        submit_started.elapsed() < std::time::Duration::from_secs(2),
        "async Submit() blocked instead of returning promptly"
    );

    // Confirm the background worker is actively executing inside the gated VFS read while
    // neither the status slot nor the event has completed yet.
    gated.wait_until_reading(1);
    assert!(!unsafe { status_is_complete(status_ptr, 0) });
    assert_eq!(
        ctx.wait_for_single_object(ev, 0),
        crate::kernel::WAIT_TIMEOUT
    );

    // `Query()` must account for in-flight submitted ops (256 - 3 = 253 empty slots).
    let mut qinfo = DStorageQueueInfoXbox {
        desc: DStorageQueueDescXbox::default(),
        empty_slot_count: 0,
        request_count_until_auto_submit: 0,
    };
    unsafe { queue_query_xbox(queue_ptr, &mut qinfo) };
    assert_eq!(qinfo.empty_slot_count, 253);

    // Release the VFS gate and wait on the Win32 event + status entry.
    gated.release_gate();
    assert_eq!(
        ctx.wait_for_single_object(ev, 5000),
        crate::kernel::WAIT_OBJECT_0
    );
    wait_status_complete(status_ptr, 0);
    assert_eq!(unsafe { status_get_hresult(status_ptr, 0) }, S_OK);
    assert_eq!(dst, payload);

    wait_queue_idle(queue_ptr);
    unsafe { queue_query_xbox(queue_ptr, &mut qinfo) };
    assert_eq!(qinfo.empty_slot_count, 256);

    let _ = ctx.close_handle(ev);
    unsafe {
        assert_eq!(queue_release(queue_ptr), 0);
        assert_eq!(status_release(status_ptr), 0);
        assert_eq!(file_release(file_ptr), 0);
    }
}

#[test]
fn xbox_async_multi_submit_preserves_strict_fifo_and_resets_reused_status_slots() {
    let _tlock = lock_and_reset_telemetry_for_test();
    let seed = [0x5Au8; 64];
    let gated = GatedVfs::new(seed.to_vec());
    let file_ptr = make_gated_file(&gated);
    let queue_ptr = make_test_queue(QueueFlavor::Xbox);
    let status_ptr = make_test_status_array(4);

    let mut stage1 = [0u8; 64];
    let mut stage2 = [0u8; 64];
    let mut stage3 = [0u8; 64];
    let mut stage4 = [0u8; 64];

    // Batch 1: gated file -> stage1, status[0]
    let req1 = DStorageRequestXbox {
        options: DStorageRequestOptionsXbox::new(0, false, 0, 0, false, false),
        destination: DStorageRequestDestinationXbox {
            destination: stage1.as_mut_ptr() as *mut c_void,
        },
        destination_size: 64,
        source: DStorageRequestSourceXbox {
            file: DStorageRequestSourceFileXbox {
                file: file_ptr,
                file_offset: 0,
            },
        },
        source_size: 64,
        intermediate_size: 0,
        cancellation_tag: 1,
        name: std::ptr::null(),
    };
    // Batch 2: stage1 -> stage2, status[1] (must observe Batch 1's write!)
    let req2 = DStorageRequestXbox {
        options: DStorageRequestOptionsXbox::new(1, false, 0, 0, false, false),
        destination: DStorageRequestDestinationXbox {
            destination: stage2.as_mut_ptr() as *mut c_void,
        },
        destination_size: 64,
        source: DStorageRequestSourceXbox {
            source: stage1.as_ptr() as *const c_void,
        },
        source_size: 64,
        intermediate_size: 0,
        cancellation_tag: 2,
        name: std::ptr::null(),
    };
    // Batch 3: stage2 -> stage3, status[2] (must observe Batch 2's write!)
    let req3 = DStorageRequestXbox {
        options: DStorageRequestOptionsXbox::new(1, false, 0, 0, false, false),
        destination: DStorageRequestDestinationXbox {
            destination: stage3.as_mut_ptr() as *mut c_void,
        },
        destination_size: 64,
        source: DStorageRequestSourceXbox {
            source: stage2.as_ptr() as *const c_void,
        },
        source_size: 64,
        intermediate_size: 0,
        cancellation_tag: 3,
        name: std::ptr::null(),
    };

    unsafe {
        queue_enqueue_request_xbox(queue_ptr, &req1);
        queue_enqueue_status(queue_ptr, status_ptr, 0);
        queue_submit(queue_ptr);

        queue_enqueue_request_xbox(queue_ptr, &req2);
        queue_enqueue_status(queue_ptr, status_ptr, 1);
        queue_submit(queue_ptr);

        queue_enqueue_request_xbox(queue_ptr, &req3);
        queue_enqueue_status(queue_ptr, status_ptr, 2);
        queue_submit(queue_ptr);
    }

    gated.wait_until_reading(1);
    // None of the three batches can complete until Batch 1's VFS gate opens.
    assert!(!unsafe { status_is_complete(status_ptr, 0) });
    assert!(!unsafe { status_is_complete(status_ptr, 1) });
    assert!(!unsafe { status_is_complete(status_ptr, 2) });

    gated.release_gate();
    wait_status_complete(status_ptr, 2);
    assert!(unsafe { status_is_complete(status_ptr, 0) });
    assert!(unsafe { status_is_complete(status_ptr, 1) });
    assert_eq!(stage1, seed);
    assert_eq!(stage2, seed);
    assert_eq!(stage3, seed);

    // Reusing status slot 0 on a subsequent enqueue must reset `IsComplete(0)` back to `false`
    // before the new batch completes!
    let gated2 = GatedVfs::new([0xC3u8; 64].to_vec());
    let file2_ptr = make_gated_file(&gated2);
    let req4 = DStorageRequestXbox {
        options: DStorageRequestOptionsXbox::new(0, false, 0, 0, false, false),
        destination: DStorageRequestDestinationXbox {
            destination: stage4.as_mut_ptr() as *mut c_void,
        },
        destination_size: 64,
        source: DStorageRequestSourceXbox {
            file: DStorageRequestSourceFileXbox {
                file: file2_ptr,
                file_offset: 0,
            },
        },
        source_size: 64,
        intermediate_size: 0,
        cancellation_tag: 4,
        name: std::ptr::null(),
    };
    unsafe {
        queue_enqueue_request_xbox(queue_ptr, &req4);
        queue_enqueue_status(queue_ptr, status_ptr, 0);
        assert!(
            !status_is_complete(status_ptr, 0),
            "EnqueueStatus must reset a reused status slot to incomplete"
        );
        queue_submit(queue_ptr);
    }
    gated2.wait_until_reading(1);
    assert!(!unsafe { status_is_complete(status_ptr, 0) });
    gated2.release_gate();
    wait_status_complete(status_ptr, 0);
    assert_eq!(stage4, [0xC3u8; 64]);

    unsafe {
        assert_eq!(queue_release(queue_ptr), 0);
        assert_eq!(status_release(status_ptr), 0);
        assert_eq!(file_release(file_ptr), 0);
        assert_eq!(file_release(file2_ptr), 0);
    }
}

#[test]
fn xbox_async_close_and_release_drain_inflight_and_keep_com_refs_alive() {
    let _tlock = lock_and_reset_telemetry_for_test();

    // Case 1: Close() drains in-flight batch while caller already released file & status refs!
    {
        let payload = [0x7Eu8; 96];
        let gated = GatedVfs::new(payload.to_vec());
        let file_ptr = make_gated_file(&gated);
        let queue_ptr = make_test_queue(QueueFlavor::Xbox);
        let status_ptr = make_test_status_array(1);
        let mut dst = [0u8; 96];
        let req = DStorageRequestXbox {
            options: DStorageRequestOptionsXbox::new(0, false, 0, 0, false, false),
            destination: DStorageRequestDestinationXbox {
                destination: dst.as_mut_ptr() as *mut c_void,
            },
            destination_size: 96,
            source: DStorageRequestSourceXbox {
                file: DStorageRequestSourceFileXbox {
                    file: file_ptr,
                    file_offset: 0,
                },
            },
            source_size: 96,
            intermediate_size: 0,
            cancellation_tag: 0xC1,
            name: std::ptr::null(),
        };

        unsafe {
            queue_enqueue_request_xbox(queue_ptr, &req);
            queue_enqueue_status(queue_ptr, status_ptr, 0);
            queue_submit(queue_ptr);
        }
        gated.wait_until_reading(1);

        // Caller drops its own COM references to BOTH file and status array while the async
        // batch is still in flight; the queue's AddRefs must keep both objects alive (> 0)!
        let file_rc_after = unsafe { file_release(file_ptr) };
        let status_rc_after = unsafe { status_release(status_ptr) };
        assert!(
            file_rc_after >= 1,
            "file must stay alive while in-flight (rc={file_rc_after})"
        );
        assert!(
            status_rc_after >= 1,
            "status array must stay alive while in-flight (rc={status_rc_after})"
        );

        let releaser = {
            let gated_clone = Arc::clone(&gated);
            std::thread::spawn(move || {
                std::thread::sleep(std::time::Duration::from_millis(15));
                gated_clone.release_gate();
            })
        };

        // Close() must block until the in-flight batch finishes and frees the last COM refs.
        unsafe {
            queue_close(queue_ptr);
            assert_eq!(queue_release(queue_ptr), 0);
        }
        releaser.join().unwrap();
        assert_eq!(dst, payload);
    }

    // Case 2: Direct Release() (without Close()) also drains all in-flight work before return.
    {
        let payload = [0x3Du8; 64];
        let gated = GatedVfs::new(payload.to_vec());
        let file_ptr = make_gated_file(&gated);
        let queue_ptr = make_test_queue(QueueFlavor::Xbox1);
        let mut dst = [0u8; 64];
        let req = DStorageRequestXbox {
            options: DStorageRequestOptionsXbox::new(0, false, 0, 0, false, false),
            destination: DStorageRequestDestinationXbox {
                destination: dst.as_mut_ptr() as *mut c_void,
            },
            destination_size: 64,
            source: DStorageRequestSourceXbox {
                file: DStorageRequestSourceFileXbox {
                    file: file_ptr,
                    file_offset: 0,
                },
            },
            source_size: 64,
            intermediate_size: 0,
            cancellation_tag: 0xC2,
            name: std::ptr::null(),
        };

        unsafe {
            queue_enqueue_request_xbox(queue_ptr, &req);
            queue_submit(queue_ptr);
        }
        gated.wait_until_reading(1);

        let releaser = {
            let gated_clone = Arc::clone(&gated);
            std::thread::spawn(move || {
                std::thread::sleep(std::time::Duration::from_millis(15));
                gated_clone.release_gate();
            })
        };

        unsafe {
            assert_eq!(queue_release(queue_ptr), 0);
            assert_eq!(file_release(file_ptr), 0);
        }
        releaser.join().unwrap();
        assert_eq!(dst, payload);
    }
}

#[test]
fn xbox_async_cancel_queued_batch_and_propagate_error_record_and_event() {
    let _tlock = lock_and_reset_telemetry_for_test();
    let payload = [0x22u8; 32];
    let gated = GatedVfs::new(payload.to_vec());
    let ctx = make_test_kernel_for_vfs(Arc::clone(&gated) as Arc<dyn TitleVfs>);
    let _kguard = KernelContext::enter(&ctx);

    let file_ptr = make_gated_file(&gated);
    let queue_ptr = make_test_queue(QueueFlavor::Xbox);
    let status_ptr = make_test_status_array(2);
    let err_ev = unsafe { queue_get_error_event(queue_ptr) };
    assert!(!err_ev.is_null());
    assert_eq!(
        ctx.wait_for_single_object(err_ev as u64, 0),
        crate::kernel::WAIT_TIMEOUT
    );

    let mut dst_batch1 = [0u8; 32];
    let mut dst_cancelled = [0xEEu8; 32];
    let mut dst_kept = [0u8; 32];
    let src_mem = [0x99u8; 32];

    let req_gate = DStorageRequestXbox {
        options: DStorageRequestOptionsXbox::new(0, false, 0, 0, false, false),
        destination: DStorageRequestDestinationXbox {
            destination: dst_batch1.as_mut_ptr() as *mut c_void,
        },
        destination_size: 32,
        source: DStorageRequestSourceXbox {
            file: DStorageRequestSourceFileXbox {
                file: file_ptr,
                file_offset: 0,
            },
        },
        source_size: 32,
        intermediate_size: 0,
        cancellation_tag: 0x1000,
        name: std::ptr::null(),
    };
    let req_cancel_queued = DStorageRequestXbox {
        options: DStorageRequestOptionsXbox::new(1, false, 0, 0, false, false),
        destination: DStorageRequestDestinationXbox {
            destination: dst_cancelled.as_mut_ptr() as *mut c_void,
        },
        destination_size: 32,
        source: DStorageRequestSourceXbox {
            source: src_mem.as_ptr() as *const c_void,
        },
        source_size: 32,
        intermediate_size: 0,
        cancellation_tag: 0xDEAD_0042,
        name: std::ptr::null(),
    };
    let req_keep = DStorageRequestXbox {
        options: DStorageRequestOptionsXbox::new(1, false, 0, 0, false, false),
        destination: DStorageRequestDestinationXbox {
            destination: dst_kept.as_mut_ptr() as *mut c_void,
        },
        destination_size: 32,
        source: DStorageRequestSourceXbox {
            source: src_mem.as_ptr() as *const c_void,
        },
        source_size: 32,
        intermediate_size: 0,
        cancellation_tag: 0x2000,
        name: std::ptr::null(),
    };
    let req_fail = DStorageRequestXbox {
        options: DStorageRequestOptionsXbox::new(1, false, 0, 0, false, false),
        destination: DStorageRequestDestinationXbox {
            destination: std::ptr::null_mut(),
        },
        destination_size: 32,
        source: DStorageRequestSourceXbox {
            source: src_mem.as_ptr() as *const c_void,
        },
        source_size: 32,
        intermediate_size: 0,
        cancellation_tag: 0xBAD0_0077,
        name: std::ptr::null(),
    };

    unsafe {
        // Batch 1 blocks inside the gated VFS read.
        queue_enqueue_request_xbox(queue_ptr, &req_gate);
        queue_enqueue_status(queue_ptr, status_ptr, 0);
        queue_submit(queue_ptr);
    }
    gated.wait_until_reading(1);

    unsafe {
        // Batch 2 queues behind Batch 1; cancel its 0xDEAD_* request before Batch 1 finishes!
        queue_enqueue_request_xbox(queue_ptr, &req_cancel_queued);
        queue_enqueue_request_xbox(queue_ptr, &req_keep);
        queue_enqueue_request_xbox(queue_ptr, &req_fail);
        queue_enqueue_status(queue_ptr, status_ptr, 1);
        queue_submit(queue_ptr);

        queue_cancel_requests_with_tag(queue_ptr, 0xFFFF_0000, 0xDEAD_0000);
    }

    gated.release_gate();
    wait_status_complete(status_ptr, 1);
    assert_eq!(unsafe { status_get_hresult(status_ptr, 0) }, S_OK);
    assert_eq!(unsafe { status_get_hresult(status_ptr, 1) }, E_POINTER);
    assert_eq!(dst_batch1, payload);
    assert_eq!(
        dst_cancelled, [0xEEu8; 32],
        "cancelled queued request must not overwrite destination"
    );
    assert_eq!(dst_kept, src_mem);

    // Error event must signal and error record must capture the async failure.
    assert_eq!(
        ctx.wait_for_single_object(err_ev as u64, 5000),
        crate::kernel::WAIT_OBJECT_0
    );
    let mut rec = DStorageErrorRecord::default();
    unsafe { queue_retrieve_error_record(queue_ptr, &mut rec) };
    assert_eq!(rec.failure_count, 1);
    assert_eq!(rec.first_failure_hresult, E_POINTER);
    assert_eq!(rec.failed_request_tag, 0xBAD0_0077);

    let _ = ctx.close_handle(err_ev as u64);
    unsafe {
        assert_eq!(queue_release(queue_ptr), 0);
        assert_eq!(status_release(status_ptr), 0);
        assert_eq!(file_release(file_ptr), 0);
    }
}

#[test]
fn dstorage_bcpack_phase_timer_records_count_and_duration() {
    let _tlock = lock_and_reset_telemetry_for_test();
    let _tables_guard = BcPackTablesGuard;
    let (table_set, fixtures) = build_synthetic_bcpack_fixture();
    set_bcpack_tables(Some(Arc::new(table_set)));

    let queue = make_test_queue(QueueFlavor::Xbox);
    let status = make_test_status_array(2);
    let mut dst_bc1 = vec![0u8; fixtures[0].expected.len()];
    let mut dst_bc3 = vec![0u8; fixtures[1].expected.len()];

    let req_bc1 = DStorageRequestXbox {
        options: DStorageRequestOptionsXbox::new(
            1,
            false,
            u32::from(fixtures[0].mode.as_raw()),
            0,
            false,
            false,
        ),
        destination: DStorageRequestDestinationXbox {
            destination: dst_bc1.as_mut_ptr() as *mut c_void,
        },
        destination_size: dst_bc1.len() as u32,
        source: DStorageRequestSourceXbox {
            source: fixtures[0].src.as_ptr() as *const c_void,
        },
        source_size: fixtures[0].src.len() as u32,
        intermediate_size: 0,
        cancellation_tag: 1,
        name: std::ptr::null(),
    };
    let req_bc3 = DStorageRequestXbox {
        options: DStorageRequestOptionsXbox::new(
            1,
            false,
            u32::from(fixtures[1].mode.as_raw()),
            0,
            false,
            false,
        ),
        destination: DStorageRequestDestinationXbox {
            destination: dst_bc3.as_mut_ptr() as *mut c_void,
        },
        destination_size: dst_bc3.len() as u32,
        source: DStorageRequestSourceXbox {
            source: fixtures[1].src.as_ptr() as *const c_void,
        },
        source_size: fixtures[1].src.len() as u32,
        intermediate_size: 0,
        cancellation_tag: 2,
        name: std::ptr::null(),
    };

    let before = begin_dstorage_phase_timers_session();
    unsafe {
        queue_enqueue_request_xbox(queue, &req_bc1);
        queue_enqueue_request_xbox(queue, &req_bc3);
        queue_enqueue_status(queue, status, 0);
        queue_submit(queue);
        wait_status_complete(status, 0);
        wait_queue_idle(queue);
        assert_eq!(status_get_hresult(status, 0), S_OK);
    }
    assert_eq!(dst_bc1, fixtures[0].expected);
    assert_eq!(dst_bc3, fixtures[1].expected);

    let delta = dstorage_phase_timers_snapshot().saturating_sub(before);
    assert_eq!(delta.decompress_bcpack.count, 2);
    assert_eq!(delta.submit_segment.count, 1);
    assert_eq!(delta.submit_to_completion.count, 1);

    unsafe {
        assert_eq!(queue_release(queue), 0);
        assert_eq!(status_release(status), 0);
    }
}

#[test]
fn partition_into_waves_parallelizes_disjoint_physical_pages_and_serializes_conflicts() {
    let mk_phys_file_req = |dst_pfns: Vec<u64>, dst_len: u32| {
        SegmentRequest::Xbox(QueuedRequestXbox {
            req: DStorageRequestXbox {
                options: DStorageRequestOptionsXbox::new(0, false, 0, 0, true, false),
                destination: DStorageRequestDestinationXbox {
                    pages: DStorageRequestDestinationPagesXbox {
                        destination_page_array: std::ptr::null(),
                        destination_page_offset: 0,
                    },
                },
                destination_size: dst_len,
                source: DStorageRequestSourceXbox {
                    file: DStorageRequestSourceFileXbox {
                        file: std::ptr::null_mut(),
                        file_offset: 0,
                    },
                },
                source_size: dst_len,
                intermediate_size: 0,
                cancellation_tag: 0,
                name: std::ptr::null(),
            },
            dst_pages: Some(dst_pfns),
            dst_page_offset: 0,
            src_pages: None,
            src_page_offset: 0,
            enqueue_error: None,
            bcpack_tables: None,
            pages_refreshed: true,
            _file_ref: None,
        })
    };

    // 1. Disjoint non-zero physical-page file reads pack into wave 0 for parallel execution.
    let disjoint_phys = vec![
        mk_phys_file_req(vec![0x1000, 0x1010], 80_000),
        mk_phys_file_req(vec![0x2000, 0x2010], 80_000),
        mk_phys_file_req(vec![0x3000], 4096),
    ];
    let waves = partition_into_waves(disjoint_phys);
    assert_eq!(waves.len(), 1);
    assert_eq!(
        waves[0].iter().map(|(i, _)| *i).collect::<Vec<_>>(),
        vec![0, 1, 2]
    );

    // 2. Overlapping PFN (0x1010 shared between req 0 and req 1) serializes into wave 1 while
    //    disjoint req 2 stays in wave 0.
    let overlapping_phys = vec![
        mk_phys_file_req(vec![0x1000, 0x1010], 80_000),
        mk_phys_file_req(vec![0x1010, 0x2000], 80_000),
        mk_phys_file_req(vec![0x3000], 4096),
    ];
    let waves = partition_into_waves(overlapping_phys);
    assert_eq!(waves.len(), 2);
    assert_eq!(
        waves[0].iter().map(|(i, _)| *i).collect::<Vec<_>>(),
        vec![0, 2]
    );
    assert_eq!(
        waves[1].iter().map(|(i, _)| *i).collect::<Vec<_>>(),
        vec![1]
    );

    // 3. Zero/unvalidated PFN falls back to Conservative and serializes with everything.
    let with_zero_pfn = vec![
        mk_phys_file_req(vec![0x1000], 4096),
        mk_phys_file_req(vec![0], 4096),
        mk_phys_file_req(vec![0x2000], 4096),
    ];
    let waves = partition_into_waves(with_zero_pfn);
    assert_eq!(waves.len(), 3);
}

#[test]
fn zlib_decompress_reusable_scratch_edge_cases_and_throughput_benchmark() {
    let _tlock = lock_and_reset_telemetry_for_test();
    use flate2::Compression;
    use flate2::write::ZlibEncoder;
    use std::io::{Read, Write};

    let encode = |data: &[u8]| -> Vec<u8> {
        let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
        enc.write_all(data).unwrap();
        enc.finish().unwrap()
    };

    let mut scratch = DStorageScratch::default();

    // 1. Exact-fit output buffer across small, medium, and large payloads.
    for size in [1usize, 16, 4096, 65_536] {
        let payload: Vec<u8> = (0..size)
            .map(|i| ((i.wrapping_mul(31) ^ (i >> 3)) & 0xFF) as u8)
            .collect();
        let comp = encode(&payload);
        let mut out = vec![0u8; size];
        let n = decompress_zlib_into(&comp, &mut out, &mut scratch.zlib).unwrap();
        assert_eq!(n, size);
        assert_eq!(out, payload);
    }

    // 2. Oversized output buffer returns exact decompressed byte count.
    let payload: Vec<u8> = (0..1024).map(|i| (i % 199) as u8).collect();
    let comp = encode(&payload);
    let mut big_out = vec![0xAAu8; 4096];
    let n = decompress_zlib_into(&comp, &mut big_out, &mut scratch.zlib).unwrap();
    assert_eq!(n, 1024);
    assert_eq!(&big_out[..1024], &payload[..]);

    // 3. Undersized output buffer fails closed with E_FAIL.
    let mut small_out = vec![0u8; 512];
    assert_eq!(
        decompress_zlib_into(&comp, &mut small_out, &mut scratch.zlib),
        Err(E_FAIL)
    );

    // 4. Truncated stream (missing Adler-32 trailer and mid-stream) fails closed.
    let mut out = vec![0u8; 1024];
    assert_eq!(
        decompress_zlib_into(&comp[..comp.len() - 1], &mut out, &mut scratch.zlib),
        Err(E_FAIL)
    );
    assert_eq!(
        decompress_zlib_into(&comp[..comp.len() / 2], &mut out, &mut scratch.zlib),
        Err(E_FAIL)
    );

    // 5. Corrupt Adler-32 checksum fails closed.
    let mut bad_adler = comp.clone();
    *bad_adler.last_mut().unwrap() ^= 0x01;
    assert_eq!(
        decompress_zlib_into(&bad_adler, &mut out, &mut scratch.zlib),
        Err(E_FAIL)
    );

    // 6. Trailing padding bytes after a valid zlib stream succeed cleanly.
    let mut padded = comp.clone();
    padded.extend_from_slice(&[0u8; 64]);
    let n = decompress_zlib_into(&padded, &mut out, &mut scratch.zlib).unwrap();
    assert_eq!(n, 1024);
    assert_eq!(out, payload);

    // 7. Empty input fails closed.
    assert_eq!(
        decompress_zlib_into(&[], &mut out, &mut scratch.zlib),
        Err(E_FAIL)
    );

    // 8. Valid empty zlib stream succeeds with 0 bytes written.
    let empty_comp = encode(&[]);
    assert_eq!(
        decompress_zlib_into(&empty_comp, &mut out, &mut scratch.zlib),
        Ok(0)
    );

    // 9. Clean-room throughput comparison: fresh `ZlibDecoder::new` vs reused `DStorageScratch`.
    let bench_payload: Vec<u8> = (0..16 * 1024).map(|i| ((i / 7) ^ (i % 29)) as u8).collect();
    let bench_comp = encode(&bench_payload);
    let mut bench_dst = vec![0u8; bench_payload.len()];
    let iters = 2_000usize;

    let t_old = std::time::Instant::now();
    for _ in 0..iters {
        let mut dec = flate2::read::ZlibDecoder::new(bench_comp.as_slice());
        let mut written = 0usize;
        while written < bench_dst.len() {
            let k = dec.read(&mut bench_dst[written..]).unwrap();
            if k == 0 {
                break;
            }
            written += k;
        }
        let mut extra = [0u8; 1];
        assert_eq!(dec.read(&mut extra).unwrap(), 0);
        assert_eq!(written, bench_payload.len());
    }
    let old_dur = t_old.elapsed();

    let t_new = std::time::Instant::now();
    for _ in 0..iters {
        let written = decompress_zlib_into(&bench_comp, &mut bench_dst, &mut scratch.zlib).unwrap();
        assert_eq!(written, bench_payload.len());
    }
    let new_dur = t_new.elapsed();
    let total_mib = (iters * bench_payload.len()) as f64 / (1024.0 * 1024.0);
    eprintln!(
        "dstorage zlib bench ({iters} x 16 KiB = {total_mib:.1} MiB): old(ZlibDecoder::new)={:.2} ms ({:.1} MiB/s), new(reused Decompress)={:.2} ms ({:.1} MiB/s), speedup={:.2}x",
        old_dur.as_secs_f64() * 1000.0,
        total_mib / old_dur.as_secs_f64().max(1e-9),
        new_dur.as_secs_f64() * 1000.0,
        total_mib / new_dur.as_secs_f64().max(1e-9),
        old_dur.as_secs_f64() / new_dur.as_secs_f64().max(1e-9),
    );
}

#[test]
fn xbox_async_concurrent_submit_and_close_never_drops_or_hangs() {
    let _tlock = lock_and_reset_telemetry_for_test();
    let src = [0xABu8; 64];

    for _ in 0..64 {
        let queue_ptr = make_test_queue(QueueFlavor::Xbox);
        let status_ptr = make_test_status_array(1);
        let mut dst = [0u8; 64];
        let req = DStorageRequestXbox {
            options: DStorageRequestOptionsXbox::new(1, false, 0, 0, false, false),
            destination: DStorageRequestDestinationXbox {
                destination: dst.as_mut_ptr() as *mut c_void,
            },
            destination_size: 64,
            source: DStorageRequestSourceXbox {
                source: src.as_ptr() as *const c_void,
            },
            source_size: 64,
            intermediate_size: 0,
            cancellation_tag: 0x55,
            name: std::ptr::null(),
        };
        unsafe {
            queue_enqueue_request_xbox(queue_ptr, &req);
            queue_enqueue_status(queue_ptr, status_ptr, 0);
        }

        let barrier = Arc::new(std::sync::Barrier::new(2));
        let b_close = Arc::clone(&barrier);
        let q_addr = queue_ptr as usize;
        let closer = std::thread::spawn(move || {
            b_close.wait();
            // SAFETY: `queue_ptr` stays alive until after both threads finish.
            unsafe { queue_close(q_addr as *mut c_void) };
        });

        barrier.wait();
        // SAFETY: `queue_ptr` is live; races `queue_close` on the sibling thread.
        unsafe { queue_submit(queue_ptr) };
        closer.join().unwrap();

        // After both `Submit` and `Close` return, either:
        // - `Submit` won `submit_lock` -> batch ran to completion (`is_complete == true`, `dst == src`), OR
        // - `Close` won `submit_lock` -> unsubmitted pending op was cleanly cancelled (`is_complete == false`, `dst == [0; 64]`).
        // It must NEVER half-execute (`dst == src` with `is_complete == false`, or vice versa).
        let complete = unsafe { status_is_complete(status_ptr, 0) };
        if complete {
            assert_eq!(unsafe { status_get_hresult(status_ptr, 0) }, S_OK);
            assert_eq!(dst, src);
        } else {
            assert_eq!(dst, [0u8; 64]);
        }

        unsafe {
            assert_eq!(queue_release(queue_ptr), 0);
            assert_eq!(status_release(status_ptr), 0);
        }
    }
}

/// A status entry and a fence signal come after every request before them: many in flight at
/// once, one of which fails.
#[test]
fn status_and_signal_follow_a_wave_with_a_failed_request() {
    const REQUESTS: usize = 24;
    const BAD: usize = 11;
    let _tlock = lock_and_reset_telemetry_for_test();
    let (ctx, temp_dir, file_ptr) = make_test_kernel_and_file("wave", b"unused");
    let _kguard = KernelContext::enter(&ctx);
    let queue_ptr = make_test_queue(QueueFlavor::Xbox);
    let status_ptr = make_test_status_array(1);
    let sources: Vec<Vec<u8>> = (0..REQUESTS).map(|i| vec![i as u8 + 1; 1 << 16]).collect();
    let mut targets = vec![vec![0u8; 1 << 16]; REQUESTS];
    let addresses: Vec<usize> = targets
        .iter_mut()
        .map(|t| t.as_mut_ptr() as usize)
        .collect();
    let status_addr = status_ptr as usize;
    let seen = Arc::new(Mutex::new(None));
    let seen_at_signal = Arc::clone(&seen);
    let (fence_ptr, fence_log) = make_mock_fence(
        &MOCK_FENCE_VTBL,
        S_OK,
        Some(Box::new(move |_| {
            let filled = addresses
                .iter()
                .enumerate()
                .filter(|&(i, &at)| {
                    // SAFETY: each address is one of the live 64 KiB targets above.
                    let target = unsafe { std::slice::from_raw_parts(at as *const u8, 1 << 16) };
                    target.iter().all(|&b| b == i as u8 + 1)
                })
                .count();
            // SAFETY: the status array outlives the queue.
            let status = unsafe { status_is_complete(status_addr as *mut c_void, 0) };
            *seen_at_signal.lock().unwrap_or_else(|e| e.into_inner()) = Some((filled, status));
        })),
    );

    // SAFETY: all pointers are live test objects, and sources and targets outlive the drain.
    unsafe {
        let vtbl = &*(*(queue_ptr as *const *const IDStorageQueueX2Vtbl));
        for (i, (source, target)) in sources.iter().zip(&mut targets).enumerate() {
            let swizzle = u16::from(i == BAD);
            let request = DStorageRequestXbox {
                options: DStorageRequestOptionsXbox::new(1, false, 0, swizzle, false, false),
                destination: DStorageRequestDestinationXbox {
                    destination: target.as_mut_ptr() as *mut c_void,
                },
                destination_size: target.len() as u32,
                source: DStorageRequestSourceXbox {
                    source: source.as_ptr() as *const c_void,
                },
                source_size: source.len() as u32,
                intermediate_size: 0,
                cancellation_tag: i as u64,
                name: std::ptr::null(),
            };
            (vtbl.enqueue_request)(queue_ptr, &request);
        }
        (vtbl.enqueue_status)(queue_ptr, status_ptr, 0);
        (vtbl.enqueue_signal)(queue_ptr, fence_ptr, 1);
        (vtbl.submit)(queue_ptr);
        wait_status_complete(status_ptr, 0);
        wait_queue_idle(queue_ptr);

        assert_eq!(status_get_hresult(status_ptr, 0), E_NOTIMPL);
        assert_eq!(fence_log.signals(), vec![1]);
        assert_eq!(
            *seen.lock().unwrap_or_else(|e| e.into_inner()),
            Some((REQUESTS - 1, true)),
            "every other target was written and the status complete when the fence was signalled"
        );
        assert_eq!(queue_release(queue_ptr), 0);
        assert_eq!(status_release(status_ptr), 0);
        assert_eq!(mock_fence_release(fence_ptr), 0);
        assert_eq!(file_release(file_ptr), 0);
    }
    let _ = std::fs::remove_dir_all(&temp_dir);
}
