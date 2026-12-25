use nyxia_hle::nyxia_guest_fn_ptr;
use std::ffi::c_void;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

use nyxia_hle::dstorage::{
    ByHandleFileInformation, DSTORAGE_REQUEST_SOURCE_MEMORY, DStorageErrorRecord,
    DStoragePriorityStats, DStorageQueueDesc, DStorageQueueDesc1, DStorageQueueDescXbox,
    DStorageQueueInfo1, DStorageQueueInfoXbox, DStorageRequestDestinationPagesXbox,
    DStorageRequestDestinationXbox, DStorageRequestOptionsXbox, DStorageRequestSourceFileXbox,
    DStorageRequestSourcePagesXbox, DStorageRequestSourceXbox, DStorageRequestXbox, DStorageStats,
    E_NOTIMPL, IDStorageFactoryVtbl, IDStorageFactoryX2Vtbl, IDStorageFileVtbl,
    IDStorageQueueX2Vtbl, IDStorageStatusArrayVtbl, IID_IDSTORAGE_FACTORY, IID_IDSTORAGE_FACTORY_X,
    IID_IDSTORAGE_FACTORY_X1, IID_IDSTORAGE_FACTORY_X2, IID_IUNKNOWN, win64_dstorage_get_factory,
    win64_xcrdapi_dstorage_get_factory,
};
use nyxia_hle::gamecore::win64_game_input_create;
use nyxia_hle::gdk::{E_FAIL, E_INVALIDARG, E_NOINTERFACE, E_POINTER, S_OK};
use nyxia_hle::kernel::{WAIT_OBJECT_0, WAIT_TIMEOUT};
use nyxia_hle::{
    KernelContext, clear_hle_trace, hle_trace_stderr_enabled, recent_hle_calls,
    set_hle_trace_stderr,
};
use nyxia_os::{default_clock, default_memory};
use nyxia_vfs::{LooseDirVfs, TitleVfs};

static TRACE_LOCK: RwLock<()> = RwLock::new(());

struct TraceGuard {
    prev: bool,
}

impl TraceGuard {
    fn new(enabled: bool) -> Self {
        let prev = hle_trace_stderr_enabled();
        clear_hle_trace();
        set_hle_trace_stderr(enabled);
        Self { prev }
    }
}

impl Drop for TraceGuard {
    fn drop(&mut self) {
        clear_hle_trace();
        set_hle_trace_stderr(self.prev);
    }
}

#[repr(C)]
struct ComObject<V> {
    lp_vtbl: *const V,
}

#[repr(C)]
struct IGameInputVtblPartial {
    query_interface: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, riid: *const u8, ppv: *mut *mut c_void) -> i32
    ),
    add_ref: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> u32),
    release: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> u32),
    get_current_timestamp: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> u64),
    get_current_reading: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            input_kind: u32,
            device: *mut c_void,
            reading: *mut *mut c_void,
        ) -> i32
    ),
    get_next_reading: usize,
    get_previous_reading: usize,
    get_temporal_reading: usize,
    register_reading_callback: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            dev: *mut c_void,
            kind: u32,
            threshold: f32,
            ctx: *mut c_void,
            cb: usize,
            token: *mut u64,
        ) -> i32
    ),
    register_device_callback: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            dev: *mut c_void,
            kind: u32,
            status: u32,
            enum_kind: u32,
            ctx: *mut c_void,
            cb: usize,
            token: *mut u64,
        ) -> i32
    ),
    register_system_button_callback: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            dev: *mut c_void,
            mask: u32,
            ctx: *mut c_void,
            cb: usize,
            token: *mut u64,
        ) -> i32
    ),
    register_keyboard_layout_callback: usize,
    stop_callback: usize,
    unregister_callback: usize,
    create_dispatcher: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, out: *mut *mut c_void) -> i32
    ),
    create_aggregate_device: usize,
    find_device_from_id: usize,
    find_device_from_object: usize,
    find_device_from_platform_handle: usize,
    find_device_from_platform_string: usize,
    enable_oem_device_support: usize,
    set_focus_policy: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void, policy: u32)),
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(1);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "nyxia-hle-dstorage-x-{prefix}-{}-{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn enter_temp_kernel(temp: &TempDir) -> (Arc<KernelContext>, nyxia_hle::KernelGuard) {
    let vfs: Arc<dyn TitleVfs> = Arc::new(LooseDirVfs::open(temp.path()).unwrap());
    let ctx = KernelContext::new(vfs, Arc::from(default_memory()), Arc::from(default_clock()));
    let guard = KernelContext::enter(&ctx);
    (ctx, guard)
}

fn wait_status_complete(st_vtbl: &IDStorageStatusArrayVtbl, status_ptr: *mut c_void, index: u32) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    // SAFETY: `status_ptr` is a live `IDStorageStatusArray*` matching `st_vtbl`.
    while !unsafe { (st_vtbl.is_complete)(status_ptr, index) } {
        assert!(
            std::time::Instant::now() < deadline,
            "timed out waiting for DirectStorage status slot {index}"
        );
        std::thread::yield_now();
    }
}

#[test]
fn dstorage_x_struct_layouts_and_vtbl_slots_match_headers() {
    // DStorageQueueDesc (Windows dstorage.h, 32 bytes)
    assert_eq!(std::mem::size_of::<DStorageQueueDesc>(), 32);
    assert_eq!(std::mem::offset_of!(DStorageQueueDesc, source_type), 0);
    assert_eq!(std::mem::offset_of!(DStorageQueueDesc, capacity), 8);
    assert_eq!(std::mem::offset_of!(DStorageQueueDesc, priority), 10);
    assert_eq!(std::mem::offset_of!(DStorageQueueDesc, name), 16);
    assert_eq!(std::mem::offset_of!(DStorageQueueDesc, device), 24);

    // DStorageQueueDescXbox (dstorage_xs.h, 24 bytes)
    assert_eq!(std::mem::size_of::<DStorageQueueDescXbox>(), 24);
    assert_eq!(std::mem::offset_of!(DStorageQueueDescXbox, source_type), 0);
    assert_eq!(std::mem::offset_of!(DStorageQueueDescXbox, capacity), 8);
    assert_eq!(std::mem::offset_of!(DStorageQueueDescXbox, priority), 10);
    assert_eq!(std::mem::offset_of!(DStorageQueueDescXbox, name), 16);

    // DStorageQueueDesc1 (dstorage_xs.h, 32 bytes)
    assert_eq!(std::mem::size_of::<DStorageQueueDesc1>(), 32);
    assert_eq!(std::mem::offset_of!(DStorageQueueDesc1, source_type), 0);
    assert_eq!(std::mem::offset_of!(DStorageQueueDesc1, capacity), 8);
    assert_eq!(std::mem::offset_of!(DStorageQueueDesc1, priority), 10);
    assert_eq!(std::mem::offset_of!(DStorageQueueDesc1, name), 16);
    assert_eq!(std::mem::offset_of!(DStorageQueueDesc1, options), 24);

    // DStorageQueueInfoXbox (dstorage_xs.h, 32 bytes) & DStorageQueueInfo1 (40 bytes)
    assert_eq!(std::mem::size_of::<DStorageQueueInfoXbox>(), 32);
    assert_eq!(std::mem::offset_of!(DStorageQueueInfoXbox, desc), 0);
    assert_eq!(
        std::mem::offset_of!(DStorageQueueInfoXbox, empty_slot_count),
        24
    );
    assert_eq!(
        std::mem::offset_of!(DStorageQueueInfoXbox, request_count_until_auto_submit),
        26
    );
    assert_eq!(std::mem::size_of::<DStorageQueueInfo1>(), 40);
    assert_eq!(std::mem::offset_of!(DStorageQueueInfo1, desc), 0);
    assert_eq!(
        std::mem::offset_of!(DStorageQueueInfo1, empty_slot_count),
        32
    );
    assert_eq!(
        std::mem::offset_of!(DStorageQueueInfo1, request_count_until_auto_submit),
        34
    );

    // DStoragePriorityStats (48 bytes)
    assert_eq!(std::mem::size_of::<DStoragePriorityStats>(), 48);
    assert_eq!(
        std::mem::offset_of!(DStoragePriorityStats, total_request_source_byte_count),
        32
    );
    assert_eq!(
        std::mem::offset_of!(DStoragePriorityStats, total_request_destination_byte_count),
        40
    );

    // DStorageStats (256 bytes)
    assert_eq!(std::mem::size_of::<DStorageStats>(), 256);
    assert_eq!(
        std::mem::offset_of!(DStorageStats, current_open_virtual_disk_count),
        192
    );
    assert_eq!(
        std::mem::offset_of!(DStorageStats, max_open_virtual_disk_count),
        193
    );
    assert_eq!(
        std::mem::offset_of!(DStorageStats, cumulative_open_virtual_disk_count),
        196
    );
    assert_eq!(std::mem::offset_of!(DStorageStats, error_count), 252);

    // Windows IDStorageFactoryVtbl: 8 slots (64 bytes)
    let ptr_sz = std::mem::size_of::<usize>();
    assert_eq!(std::mem::size_of::<IDStorageFactoryVtbl>(), 8 * ptr_sz);
    assert_eq!(
        std::mem::offset_of!(IDStorageFactoryVtbl, set_debug_flags),
        6 * ptr_sz
    );
    assert_eq!(
        std::mem::offset_of!(IDStorageFactoryVtbl, set_staging_buffer_size),
        7 * ptr_sz
    );

    // Xbox IDStorageFactoryX2Vtbl: 11 slots (88 bytes)
    assert_eq!(std::mem::size_of::<IDStorageFactoryX2Vtbl>(), 11 * ptr_sz);
    assert_eq!(
        std::mem::offset_of!(IDStorageFactoryX2Vtbl, set_cpu_affinity),
        6 * ptr_sz
    );
    assert_eq!(
        std::mem::offset_of!(IDStorageFactoryX2Vtbl, set_debug_flags),
        7 * ptr_sz
    );
    assert_eq!(
        std::mem::offset_of!(IDStorageFactoryX2Vtbl, set_staging_buffer_size),
        8 * ptr_sz
    );
    assert_eq!(
        std::mem::offset_of!(IDStorageFactoryX2Vtbl, get_stats),
        9 * ptr_sz
    );
    assert_eq!(
        std::mem::offset_of!(IDStorageFactoryX2Vtbl, create_queue1),
        10 * ptr_sz
    );

    // Xbox DSTORAGE_REQUEST_OPTIONS (dstorage_xs.h, 8 bytes)
    assert_eq!(std::mem::size_of::<DStorageRequestOptionsXbox>(), 8);

    // Xbox DSTORAGE_REQUEST (dstorage_xs.h, 72 / 0x48 bytes)
    assert_eq!(std::mem::size_of::<DStorageRequestXbox>(), 0x48);
    assert_eq!(std::mem::offset_of!(DStorageRequestXbox, options), 0x00);
    assert_eq!(std::mem::offset_of!(DStorageRequestXbox, destination), 0x08);
    assert_eq!(
        std::mem::offset_of!(DStorageRequestXbox, destination_size),
        0x18
    );
    assert_eq!(std::mem::offset_of!(DStorageRequestXbox, source), 0x20);
    assert_eq!(std::mem::offset_of!(DStorageRequestXbox, source_size), 0x30);
    assert_eq!(
        std::mem::offset_of!(DStorageRequestXbox, intermediate_size),
        0x34
    );
    assert_eq!(
        std::mem::offset_of!(DStorageRequestXbox, cancellation_tag),
        0x38
    );
    assert_eq!(std::mem::offset_of!(DStorageRequestXbox, name), 0x40);

    // Xbox IDStorageQueueX2Vtbl: 14 slots (112 bytes)
    assert_eq!(std::mem::size_of::<IDStorageQueueX2Vtbl>(), 14 * ptr_sz);
    assert_eq!(
        std::mem::offset_of!(IDStorageQueueX2Vtbl, submit),
        6 * ptr_sz
    );
    assert_eq!(
        std::mem::offset_of!(IDStorageQueueX2Vtbl, get_error_event),
        9 * ptr_sz
    );
    assert_eq!(
        std::mem::offset_of!(IDStorageQueueX2Vtbl, query),
        11 * ptr_sz
    );
    assert_eq!(
        std::mem::offset_of!(IDStorageQueueX2Vtbl, enqueue_set_event),
        12 * ptr_sz
    );
    assert_eq!(
        std::mem::offset_of!(IDStorageQueueX2Vtbl, query1),
        13 * ptr_sz
    );
}

#[test]
fn dstorage_factory_windows_vs_xbox_dispatch_and_methods() {
    let _trace_r = TRACE_LOCK.read().unwrap_or_else(|e| e.into_inner());
    let temp = TempDir::new("factory-x");
    let (_ctx, _guard) = enter_temp_kernel(&temp);

    // 1. Windows factory via dstorage.dll (null or IID_IDSTORAGE_FACTORY)
    for iid_ptr in [std::ptr::null(), IID_IDSTORAGE_FACTORY.as_ptr()] {
        let mut factory_ptr: *mut c_void = std::ptr::null_mut();
        unsafe {
            assert_eq!(win64_dstorage_get_factory(iid_ptr, &mut factory_ptr), S_OK);
        }
        assert!(!factory_ptr.is_null());

        let factory = unsafe { &*(factory_ptr as *const ComObject<IDStorageFactoryVtbl>) };
        let vtbl = unsafe { &*factory.lp_vtbl };

        for ok_iid in [IID_IUNKNOWN, IID_IDSTORAGE_FACTORY] {
            let mut qi_ptr: *mut c_void = std::ptr::null_mut();
            unsafe {
                assert_eq!(
                    (vtbl.query_interface)(factory_ptr, ok_iid.as_ptr(), &mut qi_ptr),
                    S_OK
                );
                assert_eq!(qi_ptr, factory_ptr);
                (vtbl.release)(qi_ptr);
            }
        }
        for bad_iid in [
            IID_IDSTORAGE_FACTORY_X,
            IID_IDSTORAGE_FACTORY_X1,
            IID_IDSTORAGE_FACTORY_X2,
        ] {
            let mut bad_ptr: *mut c_void = factory_ptr;
            unsafe {
                assert_eq!(
                    (vtbl.query_interface)(factory_ptr, bad_iid.as_ptr(), &mut bad_ptr),
                    E_NOINTERFACE
                );
            }
            assert!(bad_ptr.is_null());
        }
        unsafe {
            (vtbl.release)(factory_ptr);
        }
    }

    // 2. Xbox factory via dstorage.dll (X/X1/X2) and xcrdapi.dll (null/X/X1/X2)
    let xbox_factories: [(
        *const u8,
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*const u8, *mut *mut c_void) -> i32),
    ); 7] = [
        (IID_IDSTORAGE_FACTORY_X.as_ptr(), win64_dstorage_get_factory),
        (
            IID_IDSTORAGE_FACTORY_X1.as_ptr(),
            win64_dstorage_get_factory,
        ),
        (
            IID_IDSTORAGE_FACTORY_X2.as_ptr(),
            win64_dstorage_get_factory,
        ),
        (std::ptr::null(), win64_xcrdapi_dstorage_get_factory),
        (
            IID_IDSTORAGE_FACTORY_X.as_ptr(),
            win64_xcrdapi_dstorage_get_factory,
        ),
        (
            IID_IDSTORAGE_FACTORY_X1.as_ptr(),
            win64_xcrdapi_dstorage_get_factory,
        ),
        (
            IID_IDSTORAGE_FACTORY_X2.as_ptr(),
            win64_xcrdapi_dstorage_get_factory,
        ),
    ];

    for (iid_ptr, get_fn) in xbox_factories {
        let mut factory_ptr: *mut c_void = std::ptr::null_mut();
        unsafe {
            assert_eq!(get_fn(iid_ptr, &mut factory_ptr), S_OK);
        }
        assert!(!factory_ptr.is_null());

        let factory = unsafe { &*(factory_ptr as *const ComObject<IDStorageFactoryX2Vtbl>) };
        let vtbl = unsafe { &*factory.lp_vtbl };

        for q_iid in [
            IID_IUNKNOWN,
            IID_IDSTORAGE_FACTORY_X,
            IID_IDSTORAGE_FACTORY_X1,
            IID_IDSTORAGE_FACTORY_X2,
        ] {
            let mut qi_ptr: *mut c_void = std::ptr::null_mut();
            unsafe {
                assert_eq!(
                    (vtbl.query_interface)(factory_ptr, q_iid.as_ptr(), &mut qi_ptr),
                    S_OK
                );
                assert_eq!(qi_ptr, factory_ptr);
                (vtbl.release)(qi_ptr);
            }
        }

        // Cross-ABI Windows IID and unknown IID return E_NOINTERFACE and clear ppv.
        for bad_iid in [IID_IDSTORAGE_FACTORY, [0x11u8; 16]] {
            let mut bad_ptr: *mut c_void = factory_ptr;
            unsafe {
                assert_eq!(
                    (vtbl.query_interface)(factory_ptr, bad_iid.as_ptr(), &mut bad_ptr),
                    E_NOINTERFACE
                );
            }
            assert!(bad_ptr.is_null());
        }

        // SetCpuAffinity & GetStats (null-safe, zeroes non-zero sentinel struct).
        unsafe {
            (vtbl.set_cpu_affinity)(factory_ptr, 0xFF);
            (vtbl.get_stats)(factory_ptr, std::ptr::null_mut());
        }
        let mut stats = DStorageStats {
            error_count: 0xDEAD_BEEF,
            current_open_file_count: 42,
            ..Default::default()
        };
        unsafe {
            (vtbl.get_stats)(factory_ptr, &mut stats);
        }
        assert_eq!(stats, DStorageStats::default());

        // CreateQueue (Xbox) writes 32-byte DStorageQueueInfoXbox without touching guard bytes.
        let desc_x = DStorageQueueDescXbox {
            source_type: DSTORAGE_REQUEST_SOURCE_MEMORY,
            capacity: 48,
            priority: 0,
            name: std::ptr::null(),
        };
        let mut queue_x_ptr: *mut c_void = std::ptr::null_mut();
        unsafe {
            assert_eq!(
                (vtbl.create_queue)(factory_ptr, &desc_x, std::ptr::null(), &mut queue_x_ptr),
                S_OK
            );
        }
        assert!(!queue_x_ptr.is_null());
        let queue_x = unsafe { &*(queue_x_ptr as *const ComObject<IDStorageQueueX2Vtbl>) };
        let qx_vtbl = unsafe { &*queue_x.lp_vtbl };
        let mut info_buf = [0xAAu8; 40];
        unsafe {
            (qx_vtbl.query)(
                queue_x_ptr,
                info_buf.as_mut_ptr() as *mut DStorageQueueInfoXbox,
            );
            let ev1 = (qx_vtbl.get_error_event)(queue_x_ptr);
            let ev2 = (qx_vtbl.get_error_event)(queue_x_ptr);
            assert!(!ev1.is_null());
            assert!(!ev2.is_null());
            assert_ne!(ev1, ev2);
            (qx_vtbl.enqueue_set_event)(queue_x_ptr, ev1);
            (qx_vtbl.submit)(queue_x_ptr);
            (qx_vtbl.close)(queue_x_ptr);
            (qx_vtbl.release)(queue_x_ptr);
        }
        assert_eq!(
            u16::from_le_bytes([info_buf[24], info_buf[25]]),
            48,
            "Xbox Query empty_slot_count at +24"
        );
        assert_eq!(
            u16::from_le_bytes([info_buf[26], info_buf[27]]),
            48,
            "Xbox Query request_count_until_auto_submit at +26"
        );
        assert_eq!(
            &info_buf[32..40],
            &[0xAAu8; 8],
            "Xbox Query must not write past byte 32"
        );

        // CreateQueue1: inherited Query still writes 32B DStorageQueueInfoXbox; Query1 writes 40B DStorageQueueInfo1.
        let desc1 = DStorageQueueDesc1 {
            source_type: DSTORAGE_REQUEST_SOURCE_MEMORY,
            capacity: 64,
            priority: 1,
            options: 0x1234_5678_9ABC_DEF0,
            ..Default::default()
        };
        let mut queue_ptr: *mut c_void = std::ptr::null_mut();
        unsafe {
            assert_eq!(
                (vtbl.create_queue1)(factory_ptr, &desc1, std::ptr::null(), &mut queue_ptr),
                S_OK
            );
        }
        assert!(!queue_ptr.is_null());

        let queue = unsafe { &*(queue_ptr as *const ComObject<IDStorageQueueX2Vtbl>) };
        let q_vtbl = unsafe { &*queue.lp_vtbl };

        let mut info1_inherited_buf = [0xBBu8; 40];
        unsafe {
            (q_vtbl.query)(
                queue_ptr,
                info1_inherited_buf.as_mut_ptr() as *mut DStorageQueueInfoXbox,
            );
        }
        assert_eq!(
            u16::from_le_bytes([info1_inherited_buf[24], info1_inherited_buf[25]]),
            64,
            "Xbox1 inherited Query empty_slot_count at +24"
        );
        assert_eq!(
            u16::from_le_bytes([info1_inherited_buf[26], info1_inherited_buf[27]]),
            64,
            "Xbox1 inherited Query request_count_until_auto_submit at +26"
        );
        assert_eq!(
            &info1_inherited_buf[32..40],
            &[0xBBu8; 8],
            "Xbox1 inherited Query must not write past byte 32"
        );

        let mut info1_buf = [0xCCu8; 48];
        unsafe {
            (q_vtbl.query1)(queue_ptr, info1_buf.as_mut_ptr() as *mut DStorageQueueInfo1);
        }
        assert_eq!(
            u64::from_le_bytes(info1_buf[24..32].try_into().unwrap()),
            0x1234_5678_9ABC_DEF0,
            "Xbox1 Query1 must echo desc.options at +24"
        );
        assert_eq!(
            u16::from_le_bytes([info1_buf[32], info1_buf[33]]),
            64,
            "Xbox1 Query1 empty_slot_count at +32"
        );
        assert_eq!(
            u16::from_le_bytes([info1_buf[34], info1_buf[35]]),
            64,
            "Xbox1 Query1 request_count_until_auto_submit at +34"
        );
        assert_eq!(
            &info1_buf[40..48],
            &[0xCCu8; 8],
            "Xbox1 Query1 must not write past byte 40"
        );

        let src_buf = [0x5Au8; 16];
        let mut dst_buf = [0u8; 16];
        let req = DStorageRequestXbox {
            options: DStorageRequestOptionsXbox::new(1, false, 0, 0, false, false),
            destination: DStorageRequestDestinationXbox {
                destination: dst_buf.as_mut_ptr() as *mut c_void,
            },
            destination_size: dst_buf.len() as u32,
            source: DStorageRequestSourceXbox {
                source: src_buf.as_ptr() as *const c_void,
            },
            source_size: src_buf.len() as u32,
            intermediate_size: 0,
            cancellation_tag: 0x1234,
            name: std::ptr::null(),
        };

        unsafe {
            (q_vtbl.enqueue_request)(queue_ptr, &req);
            (q_vtbl.submit)(queue_ptr);
            (q_vtbl.close)(queue_ptr);
            (q_vtbl.release)(queue_ptr);
            (vtbl.release)(factory_ptr);
        }
        assert_eq!(dst_buf, src_buf);
    }
}

#[test]
fn com_hle_tracing_zero_overhead_when_disabled_and_emits_when_enabled() {
    let _lock = TRACE_LOCK.write().unwrap_or_else(|e| e.into_inner());
    let temp = TempDir::new("trace");
    fs::write(temp.path().join("sample.bin"), b"hello-dstorage").unwrap();
    let (_ctx, _guard) = enter_temp_kernel(&temp);

    // 1. Verify zero traces are emitted when stderr tracing is disabled.
    {
        let _tg = TraceGuard::new(false);

        let mut factory_ptr: *mut c_void = std::ptr::null_mut();
        unsafe {
            assert_eq!(
                win64_dstorage_get_factory(IID_IDSTORAGE_FACTORY_X2.as_ptr(), &mut factory_ptr),
                S_OK
            );
        }

        let factory = unsafe { &*(factory_ptr as *const ComObject<IDStorageFactoryX2Vtbl>) };
        let f_vtbl = unsafe { &*factory.lp_vtbl };

        let mut qi_ptr: *mut c_void = std::ptr::null_mut();
        let mut stats = DStorageStats::default();
        let mut queue_ptr: *mut c_void = std::ptr::null_mut();
        let desc = DStorageQueueDescXbox::default();
        let mut gi_ptr: *mut c_void = std::ptr::null_mut();

        unsafe {
            assert_eq!(
                (f_vtbl.query_interface)(
                    factory_ptr,
                    IID_IDSTORAGE_FACTORY_X.as_ptr(),
                    &mut qi_ptr
                ),
                S_OK
            );
            (f_vtbl.release)(qi_ptr);
            (f_vtbl.set_cpu_affinity)(factory_ptr, 1);
            (f_vtbl.get_stats)(factory_ptr, &mut stats);
            assert_eq!(
                (f_vtbl.create_queue)(factory_ptr, &desc, std::ptr::null(), &mut queue_ptr),
                S_OK
            );
            let q = &*(queue_ptr as *const ComObject<IDStorageQueueX2Vtbl>);
            ((*q.lp_vtbl).submit)(queue_ptr);
            ((*q.lp_vtbl).close)(queue_ptr);
            ((*q.lp_vtbl).release)(queue_ptr);
            (f_vtbl.release)(factory_ptr);

            assert_eq!(win64_game_input_create(&mut gi_ptr), S_OK);
            clear_hle_trace();
            let gi = &*(gi_ptr as *const ComObject<IGameInputVtblPartial>);
            ((*gi.lp_vtbl).set_focus_policy)(gi_ptr, 1);
            ((*gi.lp_vtbl).release)(gi_ptr);
        }

        assert!(
            recent_hle_calls(32).is_empty(),
            "COM methods must emit zero traces when hle_trace_stderr_enabled() is false"
        );
    }

    // 2. Verify all required COM method traces are emitted when stderr tracing is enabled.
    {
        let _tg = TraceGuard::new(true);

        let mut factory_ptr: *mut c_void = std::ptr::null_mut();
        unsafe {
            assert_eq!(
                win64_dstorage_get_factory(IID_IDSTORAGE_FACTORY_X2.as_ptr(), &mut factory_ptr),
                S_OK
            );
        }

        let factory = unsafe { &*(factory_ptr as *const ComObject<IDStorageFactoryX2Vtbl>) };
        let f_vtbl = unsafe { &*factory.lp_vtbl };

        let mut qi_ptr: *mut c_void = std::ptr::null_mut();
        let mut queue_ptr: *mut c_void = std::ptr::null_mut();
        let mut queue1_ptr: *mut c_void = std::ptr::null_mut();
        let mut file_ptr: *mut c_void = std::ptr::null_mut();
        let mut status_ptr: *mut c_void = std::ptr::null_mut();
        let mut stats = DStorageStats::default();

        let desc_x = DStorageQueueDescXbox::default();
        let desc1 = DStorageQueueDesc1::default();
        let path_w: Vec<u16> = "D:\\sample.bin\0".encode_utf16().collect();

        unsafe {
            assert_eq!(
                (f_vtbl.query_interface)(
                    factory_ptr,
                    IID_IDSTORAGE_FACTORY_X1.as_ptr(),
                    &mut qi_ptr
                ),
                S_OK
            );
            (f_vtbl.release)(qi_ptr);
            assert_eq!(
                (f_vtbl.create_queue)(factory_ptr, &desc_x, std::ptr::null(), &mut queue_ptr),
                S_OK
            );
            assert_eq!(
                (f_vtbl.create_queue1)(factory_ptr, &desc1, std::ptr::null(), &mut queue1_ptr),
                S_OK
            );
            assert_eq!(
                (f_vtbl.open_file)(
                    factory_ptr,
                    path_w.as_ptr(),
                    std::ptr::null(),
                    &mut file_ptr
                ),
                S_OK
            );
            assert_eq!(
                (f_vtbl.create_status_array)(
                    factory_ptr,
                    4,
                    std::ptr::null(),
                    std::ptr::null(),
                    &mut status_ptr
                ),
                S_OK
            );
            (f_vtbl.set_debug_flags)(factory_ptr, 0x3);
            assert_eq!((f_vtbl.set_staging_buffer_size)(factory_ptr, 1024), S_OK);
            (f_vtbl.set_cpu_affinity)(factory_ptr, 0xF);
            (f_vtbl.get_stats)(factory_ptr, &mut stats);

            // IDStorageFile methods
            let file = &*(file_ptr as *const ComObject<IDStorageFileVtbl>);
            let mut file_info = ByHandleFileInformation::default();
            assert_eq!(
                ((*file.lp_vtbl).get_file_information)(file_ptr, &mut file_info),
                S_OK
            );
            ((*file.lp_vtbl).close)(file_ptr);
            ((*file.lp_vtbl).release)(file_ptr);

            // IDStorageQueueX / X1 / X2 methods
            let q = &*(queue_ptr as *const ComObject<IDStorageQueueX2Vtbl>);
            let src_buf = [1u8; 4];
            let mut dst_buf = [0u8; 4];
            let req = DStorageRequestXbox {
                options: DStorageRequestOptionsXbox::new(1, false, 0, 0, false, false),
                destination: DStorageRequestDestinationXbox {
                    destination: dst_buf.as_mut_ptr() as *mut c_void,
                },
                destination_size: 4,
                source: DStorageRequestSourceXbox {
                    source: src_buf.as_ptr() as *const c_void,
                },
                source_size: 4,
                intermediate_size: 0,
                cancellation_tag: 0,
                name: std::ptr::null(),
            };
            ((*q.lp_vtbl).enqueue_request)(queue_ptr, &req);
            ((*q.lp_vtbl).enqueue_status)(queue_ptr, status_ptr, 0);
            ((*q.lp_vtbl).enqueue_signal)(queue_ptr, std::ptr::null_mut(), 7);
            ((*q.lp_vtbl).enqueue_set_event)(queue_ptr, 0x100usize as *mut c_void);
            ((*q.lp_vtbl).submit)(queue_ptr);
            let _ = ((*q.lp_vtbl).get_error_event)(queue_ptr);
            let mut err_rec = DStorageErrorRecord::default();
            ((*q.lp_vtbl).retrieve_error_record)(queue_ptr, &mut err_rec);
            let mut q_info_x = DStorageQueueInfoXbox {
                desc: desc_x,
                empty_slot_count: 0,
                request_count_until_auto_submit: 0,
            };
            ((*q.lp_vtbl).query)(queue_ptr, &mut q_info_x);
            ((*q.lp_vtbl).close)(queue_ptr);
            ((*q.lp_vtbl).release)(queue_ptr);

            let q1 = &*(queue1_ptr as *const ComObject<IDStorageQueueX2Vtbl>);
            let mut q_info1 = DStorageQueueInfo1 {
                desc: desc1,
                empty_slot_count: 0,
                request_count_until_auto_submit: 0,
            };
            ((*q1.lp_vtbl).query1)(queue1_ptr, &mut q_info1);
            ((*q1.lp_vtbl).release)(queue1_ptr);
            let st = &*(status_ptr as *const ComObject<IDStorageStatusArrayVtbl>);
            ((*st.lp_vtbl).release)(status_ptr);
            (f_vtbl.release)(factory_ptr);

            // IGameInput methods
            let mut gi_ptr: *mut c_void = std::ptr::null_mut();
            assert_eq!(win64_game_input_create(&mut gi_ptr), S_OK);
            let gi = &*(gi_ptr as *const ComObject<IGameInputVtblPartial>);
            let mut gi_qi: *mut c_void = std::ptr::null_mut();
            assert_eq!(
                ((*gi.lp_vtbl).query_interface)(gi_ptr, IID_IUNKNOWN.as_ptr(), &mut gi_qi),
                S_OK
            );
            ((*gi.lp_vtbl).release)(gi_qi);
            let mut reading_ptr: *mut c_void = std::ptr::null_mut();
            assert_eq!(
                ((*gi.lp_vtbl).get_current_reading)(
                    gi_ptr,
                    0x0004_0000,
                    std::ptr::null_mut(),
                    &mut reading_ptr
                ),
                S_OK
            );
            if !reading_ptr.is_null() {
                let r = &*(reading_ptr as *const ComObject<IGameInputVtblPartial>);
                ((*r.lp_vtbl).release)(reading_ptr);
            }
            let mut tok = 0u64;
            let _ = ((*gi.lp_vtbl).register_device_callback)(
                gi_ptr,
                std::ptr::null_mut(),
                0,
                0,
                0,
                std::ptr::null_mut(),
                0,
                &mut tok,
            );
            let _ = ((*gi.lp_vtbl).register_reading_callback)(
                gi_ptr,
                std::ptr::null_mut(),
                0,
                0.0,
                std::ptr::null_mut(),
                0,
                &mut tok,
            );
            let _ = ((*gi.lp_vtbl).register_system_button_callback)(
                gi_ptr,
                std::ptr::null_mut(),
                0,
                std::ptr::null_mut(),
                0,
                &mut tok,
            );
            let mut disp: *mut c_void = std::ptr::null_mut();
            let _ = ((*gi.lp_vtbl).create_dispatcher)(gi_ptr, &mut disp);
            ((*gi.lp_vtbl).set_focus_policy)(gi_ptr, 2);
            ((*gi.lp_vtbl).release)(gi_ptr);
        }

        let calls = recent_hle_calls(128);
        for expected in [
            "DStorageGetFactory(riid={62959D11-D45F-4884-A0A3-F7862EA243AE}",
            "IDStorageFactory::QueryInterface(riid={C74C2A5B-1E43-46A5-A224-9116358E1118})",
            "IDStorageFactoryX::CreateQueue(",
            "IDStorageFactoryX2::CreateQueue1(",
            "IDStorageFactory::OpenFile(path=\"sample.bin\"",
            "IDStorageFactory::CreateStatusArray(",
            "IDStorageFactory::SetDebugFlags(",
            "IDStorageFactory::SetStagingBufferSize(",
            "IDStorageFactoryX::SetCpuAffinity(",
            "IDStorageFactoryX1::GetStats(",
            "IDStorageFile::GetFileInformation(",
            "IDStorageFile::Close(",
            "IDStorageQueueX::EnqueueRequest(",
            "IDStorageQueue::EnqueueStatus(",
            "IDStorageQueue::EnqueueSignal(",
            "IDStorageQueue::EnqueueSetEvent(",
            "IDStorageQueue::Submit(",
            "IDStorageQueueX::GetErrorEvent(",
            "IDStorageQueue::RetrieveErrorRecord(",
            "IDStorageQueueX::Query(",
            "IDStorageQueueX2::Query1(",
            "IDStorageQueue::Close(",
            "IGameInput::QueryInterface(riid={00000000-0000-0000-C000-000000000046}",
            "IGameInput::GetCurrentReading(",
            "IGameInput::RegisterDeviceCallback(kind=0x0, status=0x0, token=0) -> E_INVALIDARG (0x80070057)",
            "IGameInput::RegisterReadingCallback(kind=0x0, token=0) -> E_INVALIDARG (0x80070057)",
            "IGameInput::RegisterSystemButtonCallback(mask=0x0, token=0) -> E_INVALIDARG (0x80070057)",
            "IGameInput::CreateDispatcher(",
            "IGameInput::SetFocusPolicy(",
        ] {
            assert!(
                calls.iter().any(|c| c.contains(expected)),
                "missing expected trace substring `{expected}` in {calls:#?}"
            );
        }
    }
}

#[test]
fn dstorage_xbox_get_error_event_signals_on_failure_and_resets_on_retrieve() {
    let _trace_r = TRACE_LOCK.read().unwrap_or_else(|e| e.into_inner());
    let temp = TempDir::new("error-event-1");
    let (ctx, _guard) = enter_temp_kernel(&temp);

    let mut factory_ptr: *mut c_void = std::ptr::null_mut();
    unsafe {
        assert_eq!(
            win64_xcrdapi_dstorage_get_factory(std::ptr::null(), &mut factory_ptr),
            S_OK
        );
    }
    let factory = unsafe { &*(factory_ptr as *const ComObject<IDStorageFactoryX2Vtbl>) };
    let f_vtbl = unsafe { &*factory.lp_vtbl };

    let desc_x = DStorageQueueDescXbox::default();
    let mut queue_ptr: *mut c_void = std::ptr::null_mut();
    unsafe {
        assert_eq!(
            (f_vtbl.create_queue)(factory_ptr, &desc_x, std::ptr::null(), &mut queue_ptr),
            S_OK
        );
    }
    let queue = unsafe { &*(queue_ptr as *const ComObject<IDStorageQueueX2Vtbl>) };
    let q_vtbl = unsafe { &*queue.lp_vtbl };

    // Call GetErrorEvent() before any failure -> starts nonsignalled (WAIT_TIMEOUT).
    let ev = unsafe { (q_vtbl.get_error_event)(queue_ptr) };
    assert!(!ev.is_null());
    assert_eq!(ctx.wait_for_single_object(ev as u64, 0), WAIT_TIMEOUT);

    // Submit a failing request (unsupported bcpack mode -> E_NOTIMPL).
    let mut dst_buf = [0u8; 16];
    let bad_req = DStorageRequestXbox {
        options: DStorageRequestOptionsXbox::new(1, false, 1, 0, false, false),
        destination: DStorageRequestDestinationXbox {
            destination: dst_buf.as_mut_ptr() as *mut c_void,
        },
        destination_size: 16,
        source: DStorageRequestSourceXbox {
            source: std::ptr::null(),
        },
        source_size: 16,
        intermediate_size: 0,
        cancellation_tag: 0xBAD1,
        name: std::ptr::null(),
    };
    unsafe {
        (q_vtbl.enqueue_request)(queue_ptr, &bad_req);
        (q_vtbl.submit)(queue_ptr);
    }

    // Event is now signalled (WAIT_OBJECT_0).
    assert_eq!(ctx.wait_for_single_object(ev as u64, 5000), WAIT_OBJECT_0);

    // RetrieveErrorRecord reports the failure and resets the error event.
    let mut err_rec = DStorageErrorRecord::default();
    unsafe {
        (q_vtbl.retrieve_error_record)(queue_ptr, &mut err_rec);
    }
    assert!(err_rec.failure_count >= 1);
    assert_eq!(err_rec.failed_request_tag, 0xBAD1);
    assert_eq!(ctx.wait_for_single_object(ev as u64, 0), WAIT_TIMEOUT);

    assert!(ctx.close_handle(ev as u64).is_ok());
    unsafe {
        (q_vtbl.close)(queue_ptr);
        (q_vtbl.release)(queue_ptr);
        (f_vtbl.release)(factory_ptr);
    }
}

#[test]
fn dstorage_xbox_get_error_event_presignals_pending_error_and_handles_close() {
    let _trace_r = TRACE_LOCK.read().unwrap_or_else(|e| e.into_inner());
    let temp = TempDir::new("error-event-2");
    let (ctx, _guard) = enter_temp_kernel(&temp);

    let mut factory_ptr: *mut c_void = std::ptr::null_mut();
    unsafe {
        assert_eq!(
            win64_xcrdapi_dstorage_get_factory(std::ptr::null(), &mut factory_ptr),
            S_OK
        );
    }
    let factory = unsafe { &*(factory_ptr as *const ComObject<IDStorageFactoryX2Vtbl>) };
    let f_vtbl = unsafe { &*factory.lp_vtbl };

    let desc_x = DStorageQueueDescXbox::default();
    let mut queue_ptr: *mut c_void = std::ptr::null_mut();
    unsafe {
        assert_eq!(
            (f_vtbl.create_queue)(factory_ptr, &desc_x, std::ptr::null(), &mut queue_ptr),
            S_OK
        );
    }
    let queue = unsafe { &*(queue_ptr as *const ComObject<IDStorageQueueX2Vtbl>) };
    let q_vtbl = unsafe { &*queue.lp_vtbl };

    // Submit a failing request BEFORE calling GetErrorEvent(), synchronizing via an event barrier.
    let done_ev = ctx.create_event(true, false);
    let mut dst_buf = [0u8; 8];
    let bad_req = DStorageRequestXbox {
        options: DStorageRequestOptionsXbox::new(1, false, 1, 0, false, false),
        destination: DStorageRequestDestinationXbox {
            destination: dst_buf.as_mut_ptr() as *mut c_void,
        },
        destination_size: 8,
        source: DStorageRequestSourceXbox {
            source: std::ptr::null(),
        },
        source_size: 8,
        intermediate_size: 0,
        cancellation_tag: 0xBAD2,
        name: std::ptr::null(),
    };
    unsafe {
        (q_vtbl.enqueue_request)(queue_ptr, &bad_req);
        (q_vtbl.enqueue_set_event)(queue_ptr, done_ev as usize as *mut c_void);
        (q_vtbl.submit)(queue_ptr);
    }
    assert_eq!(ctx.wait_for_single_object(done_ev, 5000), WAIT_OBJECT_0);
    assert!(ctx.close_handle(done_ev).is_ok());

    // Returned event must ALREADY be signalled (WAIT_OBJECT_0).
    let ev1 = unsafe { (q_vtbl.get_error_event)(queue_ptr) };
    assert!(!ev1.is_null());
    assert_eq!(ctx.wait_for_single_object(ev1 as u64, 0), WAIT_OBJECT_0);

    // Clear error record and close ev1.
    let mut err_rec = DStorageErrorRecord::default();
    unsafe {
        (q_vtbl.retrieve_error_record)(queue_ptr, &mut err_rec);
    }
    assert_eq!(err_rec.failure_count, 1);
    assert!(ctx.close_handle(ev1 as u64).is_ok());

    // Subsequent GetErrorEvent() + failing Submit() must still signal cleanly.
    let ev2 = unsafe { (q_vtbl.get_error_event)(queue_ptr) };
    assert!(!ev2.is_null());
    assert_eq!(ctx.wait_for_single_object(ev2 as u64, 0), WAIT_TIMEOUT);

    unsafe {
        (q_vtbl.enqueue_request)(queue_ptr, &bad_req);
        (q_vtbl.submit)(queue_ptr);
    }
    assert_eq!(ctx.wait_for_single_object(ev2 as u64, 5000), WAIT_OBJECT_0);

    assert!(ctx.close_handle(ev2 as u64).is_ok());
    unsafe {
        (q_vtbl.close)(queue_ptr);
        (q_vtbl.release)(queue_ptr);
        (f_vtbl.release)(factory_ptr);
    }
}

fn zlib_compress(data: &[u8]) -> Vec<u8> {
    use std::io::Write;
    let mut enc = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
    enc.write_all(data).unwrap();
    enc.finish().unwrap()
}

#[test]
fn dstorage_request_options_xbox_bitfield_roundtrip() {
    let default_opts = DStorageRequestOptionsXbox::default();
    assert_eq!(default_opts.as_u64, 0);
    assert!(!default_opts.zlib_decompress());
    assert_eq!(default_opts.bcpack_mode(), 0);
    assert_eq!(default_opts.swizzle_mode(), 0);
    assert!(!default_opts.destination_is_physical_pages());
    assert_eq!(default_opts.source_type(), 0);
    assert!(!default_opts.source_is_physical_pages());

    let opts = DStorageRequestOptionsXbox::new(1, true, 0xA, 0xBEEF, true, true);
    assert!(opts.zlib_decompress());
    assert_eq!(opts.bcpack_mode(), 0xA);
    assert_eq!(opts.swizzle_mode(), 0xBEEF);
    assert!(opts.destination_is_physical_pages());
    assert_eq!(opts.source_type(), 1);
    assert!(opts.source_is_physical_pages());

    let expected =
        1u64 | (0xAu64 << 1) | (0xBEEFu64 << 5) | (1u64 << 21) | (1u64 << 22) | (1u64 << 23);
    assert_eq!(opts.as_u64, expected);

    // Individual bit masks
    assert!(DStorageRequestOptionsXbox { as_u64: 1 << 0 }.zlib_decompress());
    assert_eq!(
        DStorageRequestOptionsXbox { as_u64: 0xF << 1 }.bcpack_mode(),
        0xF
    );
    assert_eq!(
        DStorageRequestOptionsXbox {
            as_u64: 0xFFFF << 5
        }
        .swizzle_mode(),
        0xFFFF
    );
    assert!(DStorageRequestOptionsXbox { as_u64: 1 << 21 }.destination_is_physical_pages());
    assert_eq!(
        DStorageRequestOptionsXbox { as_u64: 1 << 22 }.source_type(),
        1
    );
    assert!(DStorageRequestOptionsXbox { as_u64: 1 << 23 }.source_is_physical_pages());
}

#[test]
fn dstorage_xbox_file_and_memory_raw_and_zlib_end_to_end() {
    let _trace_r = TRACE_LOCK.read().unwrap_or_else(|e| e.into_inner());
    let payload: Vec<u8> = (0..1024u32).map(|i| ((i * 37) ^ (i >> 2)) as u8).collect();
    let compressed = zlib_compress(&payload);

    let temp = TempDir::new("xs-e2e");
    fs::write(temp.path().join("raw.bin"), &payload).unwrap();
    fs::write(temp.path().join("packed.zlib"), &compressed).unwrap();
    let (_ctx, _guard) = enter_temp_kernel(&temp);

    let mut factory_ptr: *mut c_void = std::ptr::null_mut();
    unsafe {
        assert_eq!(
            win64_xcrdapi_dstorage_get_factory(std::ptr::null(), &mut factory_ptr),
            S_OK
        );
    }
    let factory = unsafe { &*(factory_ptr as *const ComObject<IDStorageFactoryX2Vtbl>) };
    let f_vtbl = unsafe { &*factory.lp_vtbl };

    let mut raw_file: *mut c_void = std::ptr::null_mut();
    let mut zlib_file: *mut c_void = std::ptr::null_mut();
    let mut status_ptr: *mut c_void = std::ptr::null_mut();
    let mut queue_ptr: *mut c_void = std::ptr::null_mut();
    let raw_w: Vec<u16> = "D:\\raw.bin\0".encode_utf16().collect();
    let zlib_w: Vec<u16> = "D:\\packed.zlib\0".encode_utf16().collect();
    let desc_x = DStorageQueueDescXbox::default();
    unsafe {
        assert_eq!(
            (f_vtbl.open_file)(factory_ptr, raw_w.as_ptr(), std::ptr::null(), &mut raw_file),
            S_OK
        );
        assert_eq!(
            (f_vtbl.open_file)(
                factory_ptr,
                zlib_w.as_ptr(),
                std::ptr::null(),
                &mut zlib_file
            ),
            S_OK
        );
        assert_eq!(
            (f_vtbl.create_status_array)(
                factory_ptr,
                8,
                std::ptr::null(),
                std::ptr::null(),
                &mut status_ptr
            ),
            S_OK
        );
        assert_eq!(
            (f_vtbl.create_queue)(factory_ptr, &desc_x, std::ptr::null(), &mut queue_ptr),
            S_OK
        );
    }

    let q = unsafe { &*(queue_ptr as *const ComObject<IDStorageQueueX2Vtbl>) };
    let q_vtbl = unsafe { &*q.lp_vtbl };
    let st = unsafe { &*(status_ptr as *const ComObject<IDStorageStatusArrayVtbl>) };
    let st_vtbl = unsafe { &*st.lp_vtbl };

    let mut dst_file_raw = vec![0u8; payload.len()];
    let mut dst_mem_raw = vec![0u8; payload.len()];
    let mut dst_file_zlib = vec![0u8; payload.len()];
    let mut dst_mem_zlib = vec![0u8; payload.len()];

    // 0: File -> Memory uncompressed
    let req0 = DStorageRequestXbox {
        options: DStorageRequestOptionsXbox::new(0, false, 0, 0, false, false),
        destination: DStorageRequestDestinationXbox {
            destination: dst_file_raw.as_mut_ptr() as *mut c_void,
        },
        destination_size: dst_file_raw.len() as u32,
        source: DStorageRequestSourceXbox {
            file: DStorageRequestSourceFileXbox {
                file: raw_file,
                file_offset: 0,
            },
        },
        source_size: payload.len() as u32,
        intermediate_size: 0,
        cancellation_tag: 0x1001,
        name: std::ptr::null(),
    };
    // 1: Memory -> Memory uncompressed
    let req1 = DStorageRequestXbox {
        options: DStorageRequestOptionsXbox::new(1, false, 0, 0, false, false),
        destination: DStorageRequestDestinationXbox {
            destination: dst_mem_raw.as_mut_ptr() as *mut c_void,
        },
        destination_size: dst_mem_raw.len() as u32,
        source: DStorageRequestSourceXbox {
            source: payload.as_ptr() as *const c_void,
        },
        source_size: payload.len() as u32,
        intermediate_size: 0,
        cancellation_tag: 0x1002,
        name: std::ptr::null(),
    };
    // 2: File -> Memory RFC 1950 zlib
    let req2 = DStorageRequestXbox {
        options: DStorageRequestOptionsXbox::new(0, true, 0, 0, false, false),
        destination: DStorageRequestDestinationXbox {
            destination: dst_file_zlib.as_mut_ptr() as *mut c_void,
        },
        destination_size: dst_file_zlib.len() as u32,
        source: DStorageRequestSourceXbox {
            file: DStorageRequestSourceFileXbox {
                file: zlib_file,
                file_offset: 0,
            },
        },
        source_size: compressed.len() as u32,
        intermediate_size: compressed.len() as u32,
        cancellation_tag: 0x1003,
        name: std::ptr::null(),
    };
    // 3: Memory -> Memory RFC 1950 zlib
    let req3 = DStorageRequestXbox {
        options: DStorageRequestOptionsXbox::new(1, true, 0, 0, false, false),
        destination: DStorageRequestDestinationXbox {
            destination: dst_mem_zlib.as_mut_ptr() as *mut c_void,
        },
        destination_size: dst_mem_zlib.len() as u32,
        source: DStorageRequestSourceXbox {
            source: compressed.as_ptr() as *const c_void,
        },
        source_size: compressed.len() as u32,
        intermediate_size: 0,
        cancellation_tag: 0x1004,
        name: std::ptr::null(),
    };
    // 4: Zero-size no-op with null pointers -> S_OK
    let req4 = DStorageRequestXbox {
        options: DStorageRequestOptionsXbox::new(1, false, 0, 0, false, false),
        destination: DStorageRequestDestinationXbox {
            destination: std::ptr::null_mut(),
        },
        destination_size: 0,
        source: DStorageRequestSourceXbox {
            source: std::ptr::null(),
        },
        source_size: 0,
        intermediate_size: 0,
        cancellation_tag: 0x1005,
        name: std::ptr::null(),
    };
    // 5: Non-zero destination size with null destination -> E_POINTER
    let req5 = DStorageRequestXbox {
        options: DStorageRequestOptionsXbox::new(1, false, 0, 0, false, false),
        destination: DStorageRequestDestinationXbox {
            destination: std::ptr::null_mut(),
        },
        destination_size: 16,
        source: DStorageRequestSourceXbox {
            source: payload.as_ptr() as *const c_void,
        },
        source_size: 16,
        intermediate_size: 0,
        cancellation_tag: 0x1006,
        name: std::ptr::null(),
    };

    unsafe {
        (q_vtbl.enqueue_request)(queue_ptr, &req0);
        (q_vtbl.enqueue_status)(queue_ptr, status_ptr, 0);
        (q_vtbl.enqueue_request)(queue_ptr, &req1);
        (q_vtbl.enqueue_status)(queue_ptr, status_ptr, 1);
        (q_vtbl.enqueue_request)(queue_ptr, &req2);
        (q_vtbl.enqueue_status)(queue_ptr, status_ptr, 2);
        (q_vtbl.enqueue_request)(queue_ptr, &req3);
        (q_vtbl.enqueue_status)(queue_ptr, status_ptr, 3);
        (q_vtbl.enqueue_request)(queue_ptr, &req4);
        (q_vtbl.enqueue_status)(queue_ptr, status_ptr, 4);
        (q_vtbl.enqueue_request)(queue_ptr, &req5);
        (q_vtbl.enqueue_status)(queue_ptr, status_ptr, 5);
        (q_vtbl.submit)(queue_ptr);
    }
    wait_status_complete(st_vtbl, status_ptr, 5);

    assert_eq!(dst_file_raw, payload);
    assert_eq!(dst_mem_raw, payload);
    assert_eq!(dst_file_zlib, payload);
    assert_eq!(dst_mem_zlib, payload);

    for idx in 0..5 {
        unsafe {
            assert!((st_vtbl.is_complete)(status_ptr, idx));
            assert_eq!((st_vtbl.get_hresult)(status_ptr, idx), S_OK);
        }
    }
    unsafe {
        assert!((st_vtbl.is_complete)(status_ptr, 5));
        assert_eq!((st_vtbl.get_hresult)(status_ptr, 5), E_POINTER);
    }

    unsafe {
        let mut err_rec = DStorageErrorRecord::default();
        (q_vtbl.retrieve_error_record)(queue_ptr, &mut err_rec);
        assert_eq!(err_rec.failure_count, 1);
        assert_eq!(err_rec.first_failure_hresult, E_POINTER);
        assert_eq!(err_rec.failed_request_tag, 0x1006);

        let f1 = &*(raw_file as *const ComObject<IDStorageFileVtbl>);
        let f2 = &*(zlib_file as *const ComObject<IDStorageFileVtbl>);
        ((*f1.lp_vtbl).release)(raw_file);
        ((*f2.lp_vtbl).release)(zlib_file);
        (st_vtbl.release)(status_ptr);
        (q_vtbl.close)(queue_ptr);
        (q_vtbl.release)(queue_ptr);
        (f_vtbl.release)(factory_ptr);
    }
}

#[test]
fn dstorage_xbox_corrupt_zlib_and_unsupported_flags_and_cancel() {
    let _trace_r = TRACE_LOCK.read().unwrap_or_else(|e| e.into_inner());
    let payload = b"directstorage-xbox-zlib-failure-check-payload-0123456789";
    let valid_zlib = zlib_compress(payload);
    let mut bad_checksum = valid_zlib.clone();
    if let Some(last) = bad_checksum.last_mut() {
        *last ^= 0xFF;
    }
    let truncated = &valid_zlib[..valid_zlib.len() / 2];

    let temp = TempDir::new("xs-errors-cancel");
    let (_ctx, _guard) = enter_temp_kernel(&temp);

    let mut factory_ptr: *mut c_void = std::ptr::null_mut();
    unsafe {
        assert_eq!(
            win64_xcrdapi_dstorage_get_factory(std::ptr::null(), &mut factory_ptr),
            S_OK
        );
    }
    let factory = unsafe { &*(factory_ptr as *const ComObject<IDStorageFactoryX2Vtbl>) };
    let f_vtbl = unsafe { &*factory.lp_vtbl };

    let mut status_ptr: *mut c_void = std::ptr::null_mut();
    let mut queue_ptr: *mut c_void = std::ptr::null_mut();
    let desc_x = DStorageQueueDescXbox::default();
    unsafe {
        assert_eq!(
            (f_vtbl.create_status_array)(
                factory_ptr,
                16,
                std::ptr::null(),
                std::ptr::null(),
                &mut status_ptr
            ),
            S_OK
        );
        assert_eq!(
            (f_vtbl.create_queue)(factory_ptr, &desc_x, std::ptr::null(), &mut queue_ptr),
            S_OK
        );
    }
    let q = unsafe { &*(queue_ptr as *const ComObject<IDStorageQueueX2Vtbl>) };
    let q_vtbl = unsafe { &*q.lp_vtbl };
    let st = unsafe { &*(status_ptr as *const ComObject<IDStorageStatusArrayVtbl>) };
    let st_vtbl = unsafe { &*st.lp_vtbl };

    let mut dst = vec![0u8; payload.len()];
    let mut short_dst = vec![0u8; 4];

    // Corrupt zlib cases: garbage, bad Adler-32 checksum, truncated, overflow destination.
    let cases: [(&[u8], *mut u8, usize, u64, i32); 4] = [
        (
            b"not-zlib-at-all!",
            dst.as_mut_ptr(),
            dst.len(),
            0x2001,
            E_FAIL,
        ),
        (&bad_checksum, dst.as_mut_ptr(), dst.len(), 0x2002, E_FAIL),
        (truncated, dst.as_mut_ptr(), dst.len(), 0x2003, E_FAIL),
        (
            &valid_zlib,
            short_dst.as_mut_ptr(),
            short_dst.len(),
            0x2004,
            E_FAIL,
        ),
    ];
    for (i, (src, dst_ptr, dst_len, tag, _)) in cases.iter().enumerate() {
        let req = DStorageRequestXbox {
            options: DStorageRequestOptionsXbox::new(1, true, 0, 0, false, false),
            destination: DStorageRequestDestinationXbox {
                destination: *dst_ptr as *mut c_void,
            },
            destination_size: *dst_len as u32,
            source: DStorageRequestSourceXbox {
                source: src.as_ptr() as *const c_void,
            },
            source_size: src.len() as u32,
            intermediate_size: 0,
            cancellation_tag: *tag,
            name: std::ptr::null(),
        };
        unsafe {
            (q_vtbl.enqueue_request)(queue_ptr, &req);
            (q_vtbl.enqueue_status)(queue_ptr, status_ptr, i as u32);
        }
    }

    // Unsupported flags: bcpack and swizzle return E_NOTIMPL.
    let unsupported_opts = [
        DStorageRequestOptionsXbox::new(1, false, 1, 0, false, false),
        DStorageRequestOptionsXbox::new(1, false, 0, 1, false, false),
    ];
    for (j, opts) in unsupported_opts.iter().enumerate() {
        let req = DStorageRequestXbox {
            options: *opts,
            destination: DStorageRequestDestinationXbox {
                destination: dst.as_mut_ptr() as *mut c_void,
            },
            destination_size: dst.len() as u32,
            source: DStorageRequestSourceXbox {
                source: payload.as_ptr() as *const c_void,
            },
            source_size: payload.len() as u32,
            intermediate_size: 0,
            cancellation_tag: 0x3000 + j as u64,
            name: std::ptr::null(),
        };
        unsafe {
            (q_vtbl.enqueue_request)(queue_ptr, &req);
            (q_vtbl.enqueue_status)(queue_ptr, status_ptr, (4 + j) as u32);
        }
    }

    unsafe {
        (q_vtbl.submit)(queue_ptr);
    }
    wait_status_complete(st_vtbl, status_ptr, (4 + unsupported_opts.len() - 1) as u32);

    for (i, (_, _, _, _, expected_hr)) in cases.iter().enumerate() {
        unsafe {
            assert!((st_vtbl.is_complete)(status_ptr, i as u32));
            assert_eq!((st_vtbl.get_hresult)(status_ptr, i as u32), *expected_hr);
        }
    }
    for j in 0..unsupported_opts.len() {
        unsafe {
            assert!((st_vtbl.is_complete)(status_ptr, (4 + j) as u32));
            assert_eq!((st_vtbl.get_hresult)(status_ptr, (4 + j) as u32), E_NOTIMPL);
        }
    }

    let mut err_rec = DStorageErrorRecord::default();
    unsafe {
        (q_vtbl.retrieve_error_record)(queue_ptr, &mut err_rec);
    }
    assert_eq!(err_rec.failure_count, 6);
    assert_eq!(err_rec.first_failure_hresult, E_FAIL);
    assert_eq!(err_rec.failed_request_tag, 0x2001);

    // CancelRequestsWithTag cancels matching RequestXbox entries and keeps others.
    let mut keep_dst = [0u8; 4];
    let mut drop_dst = [0u8; 4];
    let keep_src = [0x11u8, 0x22, 0x33, 0x44];
    let drop_src = [0xAAu8, 0xBB, 0xCC, 0xDD];
    let keep_req = DStorageRequestXbox {
        options: DStorageRequestOptionsXbox::new(1, false, 0, 0, false, false),
        destination: DStorageRequestDestinationXbox {
            destination: keep_dst.as_mut_ptr() as *mut c_void,
        },
        destination_size: 4,
        source: DStorageRequestSourceXbox {
            source: keep_src.as_ptr() as *const c_void,
        },
        source_size: 4,
        intermediate_size: 0,
        cancellation_tag: 0xABCD_0001,
        name: std::ptr::null(),
    };
    let drop_req = DStorageRequestXbox {
        options: DStorageRequestOptionsXbox::new(1, false, 0, 0, false, false),
        destination: DStorageRequestDestinationXbox {
            destination: drop_dst.as_mut_ptr() as *mut c_void,
        },
        destination_size: 4,
        source: DStorageRequestSourceXbox {
            source: drop_src.as_ptr() as *const c_void,
        },
        source_size: 4,
        intermediate_size: 0,
        cancellation_tag: 0xDEAD_0002,
        name: std::ptr::null(),
    };
    unsafe {
        (q_vtbl.enqueue_request)(queue_ptr, &keep_req);
        (q_vtbl.enqueue_request)(queue_ptr, &drop_req);
        (q_vtbl.enqueue_status)(queue_ptr, status_ptr, 0);
        (q_vtbl.cancel_requests_with_tag)(queue_ptr, 0xFFFF_0000, 0xDEAD_0000);
        (q_vtbl.submit)(queue_ptr);
    }
    wait_status_complete(st_vtbl, status_ptr, 0);
    assert_eq!(keep_dst, keep_src);
    assert_eq!(drop_dst, [0u8; 4]);

    unsafe {
        (st_vtbl.release)(status_ptr);
        (q_vtbl.close)(queue_ptr);
        (q_vtbl.release)(queue_ptr);
        (f_vtbl.release)(factory_ptr);
    }
}

#[test]
fn dstorage_xbox_physical_pages_raw_zlib_and_errors() {
    use nyxia_hle::kernel::{
        MEM_COALESCE_PLACEHOLDERS, MEM_PHYSICAL, MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE,
        MEM_REPLACE_PLACEHOLDER, MEM_RESERVE, MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS,
    };
    use nyxia_hle::register_gamecore_exports;

    const PHYS_PAGE: usize = 65_536;

    let _trace_r = TRACE_LOCK.read().unwrap_or_else(|e| e.into_inner());
    let temp = TempDir::new("xs-phys-e2e");

    // Payload spanning a 64 KiB page boundary when written with a non-zero offset.
    let offset = PHYS_PAGE - 300;
    let payload: Vec<u8> = (0..1200u32)
        .map(|i| ((i * 53) ^ (i >> 3) ^ 0xA5) as u8)
        .collect();
    let compressed = zlib_compress(&payload);
    fs::write(temp.path().join("raw.bin"), &payload).unwrap();
    fs::write(temp.path().join("packed.zlib"), &compressed).unwrap();

    let (ctx, _guard) = enter_temp_kernel(&temp);
    let mut exports = nyxia_hle::ExportRegistry::new();
    register_gamecore_exports(&mut exports);
    let resolve = |name: &str| {
        exports
            .resolve(
                "xmem.dll",
                &nyxia_hle::pe::ImportSymbol::Name {
                    name: name.to_string(),
                    hint: 0,
                },
            )
            .unwrap_or_else(|| panic!("missing xmem!{name}"))
    };
    let xmem_valloc: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, usize, u32, u64, u32) -> *mut c_void
    ) = unsafe { std::mem::transmute(resolve("XMemVirtualAlloc")) };
    let xmem_alloc_phys: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(u32, *mut u64, *mut u64) -> i32
    ) = unsafe { std::mem::transmute(resolve("XMemAllocatePhysicalPages")) };
    let xmem_free_phys: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(usize, *const u64) -> i32) =
        unsafe { std::mem::transmute(resolve("XMemFreePhysicalPages")) };
    let xmem_map_phys: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, usize, *const u64) -> *mut c_void
    ) = unsafe { std::mem::transmute(resolve("XMemMapPhysicalPages")) };

    let mut page_count = 6u64;
    let mut pfns = [0u64; 6];
    let va_a = unsafe {
        assert_eq!(xmem_alloc_phys(0, &mut page_count, pfns.as_mut_ptr()), 1);
        xmem_valloc(
            std::ptr::null_mut(),
            6 * PHYS_PAGE,
            MEM_RESERVE | MEM_PHYSICAL,
            0,
            PAGE_NOACCESS,
        )
    };
    let va_alias = unsafe {
        xmem_valloc(
            std::ptr::null_mut(),
            2 * PHYS_PAGE,
            MEM_RESERVE | MEM_PHYSICAL,
            0,
            PAGE_NOACCESS,
        )
    };
    let ph_base = unsafe {
        xmem_valloc(
            std::ptr::null_mut(),
            3 * PHYS_PAGE,
            MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
            0,
            PAGE_NOACCESS,
        )
    };
    assert!(!va_a.is_null() && !va_alias.is_null() && !ph_base.is_null());
    for (i, &pfn) in pfns.iter().enumerate() {
        assert_eq!(pfn & 0xF, 0);
        assert_eq!(pfn, pfns[0] + (i as u64) * 16);
    }
    let ph_phys = ph_base as usize + PHYS_PAGE;
    assert!(ctx.virtual_free(
        ph_base as usize,
        PHYS_PAGE,
        MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER
    ));
    unsafe {
        assert_eq!(
            xmem_valloc(
                ph_phys as *mut c_void,
                2 * PHYS_PAGE,
                MEM_REPLACE_PLACEHOLDER | MEM_PHYSICAL | MEM_RESERVE,
                0,
                PAGE_NOACCESS,
            ) as usize,
            ph_phys
        );
        assert_eq!(xmem_map_phys(va_a, 6, pfns.as_ptr()), va_a);
        assert_eq!(xmem_map_phys(va_alias, 2, pfns.as_ptr()), va_alias);
        assert_eq!(
            xmem_map_phys(ph_phys as *mut c_void, 2, pfns.as_ptr()),
            ph_phys as *mut c_void
        );
    }

    let mut factory_ptr: *mut c_void = std::ptr::null_mut();
    let mut raw_file: *mut c_void = std::ptr::null_mut();
    let mut zlib_file: *mut c_void = std::ptr::null_mut();
    let mut status_ptr: *mut c_void = std::ptr::null_mut();
    let mut queue_ptr: *mut c_void = std::ptr::null_mut();
    let raw_w: Vec<u16> = "D:\\raw.bin\0".encode_utf16().collect();
    let zlib_w: Vec<u16> = "D:\\packed.zlib\0".encode_utf16().collect();
    let desc_x = DStorageQueueDescXbox::default();
    unsafe {
        assert_eq!(
            win64_xcrdapi_dstorage_get_factory(std::ptr::null(), &mut factory_ptr),
            S_OK
        );
    }
    let factory = unsafe { &*(factory_ptr as *const ComObject<IDStorageFactoryX2Vtbl>) };
    let f_vtbl = unsafe { &*factory.lp_vtbl };
    unsafe {
        assert_eq!(
            (f_vtbl.open_file)(factory_ptr, raw_w.as_ptr(), std::ptr::null(), &mut raw_file),
            S_OK
        );
        assert_eq!(
            (f_vtbl.open_file)(
                factory_ptr,
                zlib_w.as_ptr(),
                std::ptr::null(),
                &mut zlib_file
            ),
            S_OK
        );
        assert_eq!(
            (f_vtbl.create_status_array)(
                factory_ptr,
                16,
                std::ptr::null(),
                std::ptr::null(),
                &mut status_ptr
            ),
            S_OK
        );
        assert_eq!(
            (f_vtbl.create_queue)(factory_ptr, &desc_x, std::ptr::null(), &mut queue_ptr),
            S_OK
        );
    }
    let q = unsafe { &*(queue_ptr as *const ComObject<IDStorageQueueX2Vtbl>) };
    let q_vtbl = unsafe { &*q.lp_vtbl };
    let st = unsafe { &*(status_ptr as *const ComObject<IDStorageStatusArrayVtbl>) };
    let st_vtbl = unsafe { &*st.lp_vtbl };

    // 0: File -> Pages (raw, crosses 64 KiB boundary). Overwrite stack PFN slice before Submit!
    let mut dst_pfn_buf = [pfns[0] as usize, pfns[1] as usize];
    let req0 = DStorageRequestXbox {
        options: DStorageRequestOptionsXbox::new(0, false, 0, 0, true, false),
        destination: DStorageRequestDestinationXbox {
            pages: DStorageRequestDestinationPagesXbox {
                destination_page_array: dst_pfn_buf.as_ptr(),
                destination_page_offset: offset as u16,
            },
        },
        destination_size: payload.len() as u32,
        source: DStorageRequestSourceXbox {
            file: DStorageRequestSourceFileXbox {
                file: raw_file,
                file_offset: 0,
            },
        },
        source_size: payload.len() as u32,
        intermediate_size: 0,
        cancellation_tag: 0x4000,
        name: std::ptr::null(),
    };
    unsafe {
        (q_vtbl.enqueue_request)(queue_ptr, &req0);
        (q_vtbl.enqueue_status)(queue_ptr, status_ptr, 0);
    }
    // Mutate the stack array after enqueue to prove enqueue-time snapshotting.
    dst_pfn_buf = [0, 0];
    let _ = dst_pfn_buf;

    // 1: File -> Pages (zlib, crosses 64 KiB boundary on pages [2, 3]).
    let dst_pfn_23 = [pfns[2] as usize, pfns[3] as usize];
    let req1 = DStorageRequestXbox {
        options: DStorageRequestOptionsXbox::new(0, true, 0, 0, true, false),
        destination: DStorageRequestDestinationXbox {
            pages: DStorageRequestDestinationPagesXbox {
                destination_page_array: dst_pfn_23.as_ptr(),
                destination_page_offset: offset as u16,
            },
        },
        destination_size: payload.len() as u32,
        source: DStorageRequestSourceXbox {
            file: DStorageRequestSourceFileXbox {
                file: zlib_file,
                file_offset: 0,
            },
        },
        source_size: compressed.len() as u32,
        intermediate_size: compressed.len() as u32,
        cancellation_tag: 0x4001,
        name: std::ptr::null(),
    };

    // 2: Memory -> Pages (zlib, into pages [4, 5] at offset 0).
    let dst_pfn_45 = [pfns[4] as usize, pfns[5] as usize];
    let req2 = DStorageRequestXbox {
        options: DStorageRequestOptionsXbox::new(1, true, 0, 0, true, false),
        destination: DStorageRequestDestinationXbox {
            pages: DStorageRequestDestinationPagesXbox {
                destination_page_array: dst_pfn_45.as_ptr(),
                destination_page_offset: 0,
            },
        },
        destination_size: payload.len() as u32,
        source: DStorageRequestSourceXbox {
            source: compressed.as_ptr() as *const c_void,
        },
        source_size: compressed.len() as u32,
        intermediate_size: 0,
        cancellation_tag: 0x4002,
        name: std::ptr::null(),
    };

    // 3: Memory -> Pages (raw compressed bytes staged into page 5 for pages->memory zlib test).
    let src_comp_pfn = [pfns[5] as usize];
    let comp_offset = 1024usize;
    let req3 = DStorageRequestXbox {
        options: DStorageRequestOptionsXbox::new(1, false, 0, 0, true, false),
        destination: DStorageRequestDestinationXbox {
            pages: DStorageRequestDestinationPagesXbox {
                destination_page_array: src_comp_pfn.as_ptr(),
                destination_page_offset: comp_offset as u16,
            },
        },
        destination_size: compressed.len() as u32,
        source: DStorageRequestSourceXbox {
            source: compressed.as_ptr() as *const c_void,
        },
        source_size: compressed.len() as u32,
        intermediate_size: 0,
        cancellation_tag: 0x4003,
        name: std::ptr::null(),
    };

    unsafe {
        (q_vtbl.enqueue_request)(queue_ptr, &req1);
        (q_vtbl.enqueue_status)(queue_ptr, status_ptr, 1);
        (q_vtbl.enqueue_request)(queue_ptr, &req2);
        (q_vtbl.enqueue_status)(queue_ptr, status_ptr, 2);
        (q_vtbl.enqueue_request)(queue_ptr, &req3);
        (q_vtbl.enqueue_status)(queue_ptr, status_ptr, 3);
        (q_vtbl.submit)(queue_ptr);
    }
    wait_status_complete(st_vtbl, status_ptr, 3);

    for idx in 0..4 {
        unsafe {
            assert!((st_vtbl.is_complete)(status_ptr, idx));
            assert_eq!((st_vtbl.get_hresult)(status_ptr, idx), S_OK);
        }
    }

    // Verify immediate visibility through aliased VA (`va_alias`), placeholder-replaced VA (`ph_phys`), and `va_a`.
    unsafe {
        let alias_slice =
            std::slice::from_raw_parts(va_alias.cast::<u8>().add(offset), payload.len());
        assert_eq!(alias_slice, payload.as_slice());

        let ph_slice =
            std::slice::from_raw_parts((ph_phys as *const u8).add(offset), payload.len());
        assert_eq!(ph_slice, payload.as_slice());

        let z_slice = std::slice::from_raw_parts(
            va_a.cast::<u8>().add(2 * PHYS_PAGE + offset),
            payload.len(),
        );
        assert_eq!(z_slice, payload.as_slice());

        let m_slice =
            std::slice::from_raw_parts(va_a.cast::<u8>().add(4 * PHYS_PAGE), payload.len());
        assert_eq!(m_slice, payload.as_slice());
    }

    // 4: Pages -> Memory (raw, crosses boundary from pages [0, 1]).
    let mut mem_from_phys_raw = vec![0u8; payload.len()];
    let src_pfn_01 = [pfns[0] as usize, pfns[1] as usize];
    let req4 = DStorageRequestXbox {
        options: DStorageRequestOptionsXbox::new(0, false, 0, 0, false, true),
        destination: DStorageRequestDestinationXbox {
            destination: mem_from_phys_raw.as_mut_ptr() as *mut c_void,
        },
        destination_size: payload.len() as u32,
        source: DStorageRequestSourceXbox {
            pages: DStorageRequestSourcePagesXbox {
                source_page_array: src_pfn_01.as_ptr(),
                source_page_offset: offset as u16,
            },
        },
        source_size: payload.len() as u32,
        intermediate_size: 0,
        cancellation_tag: 0x4004,
        name: std::ptr::null(),
    };

    // 5: Pages -> Memory (zlib, from page 5 offset 1024).
    let mut mem_from_phys_zlib = vec![0u8; payload.len()];
    let req5 = DStorageRequestXbox {
        options: DStorageRequestOptionsXbox::new(0, true, 0, 0, false, true),
        destination: DStorageRequestDestinationXbox {
            destination: mem_from_phys_zlib.as_mut_ptr() as *mut c_void,
        },
        destination_size: payload.len() as u32,
        source: DStorageRequestSourceXbox {
            pages: DStorageRequestSourcePagesXbox {
                source_page_array: src_comp_pfn.as_ptr(),
                source_page_offset: comp_offset as u16,
            },
        },
        source_size: compressed.len() as u32,
        intermediate_size: 0,
        cancellation_tag: 0x4005,
        name: std::ptr::null(),
    };

    // 6: Pages -> Pages (raw, overlapping copy inside page 4 offset 0 -> offset 256).
    let pfn_4 = [pfns[4] as usize];
    let req6 = DStorageRequestXbox {
        options: DStorageRequestOptionsXbox::new(0, false, 0, 0, true, true),
        destination: DStorageRequestDestinationXbox {
            pages: DStorageRequestDestinationPagesXbox {
                destination_page_array: pfn_4.as_ptr(),
                destination_page_offset: 256,
            },
        },
        destination_size: payload.len() as u32,
        source: DStorageRequestSourceXbox {
            pages: DStorageRequestSourcePagesXbox {
                source_page_array: pfn_4.as_ptr(),
                source_page_offset: 0,
            },
        },
        source_size: payload.len() as u32,
        intermediate_size: 0,
        cancellation_tag: 0x4006,
        name: std::ptr::null(),
    };

    // 7: Null destination page array -> E_POINTER.
    let req7 = DStorageRequestXbox {
        options: DStorageRequestOptionsXbox::new(1, false, 0, 0, true, false),
        destination: DStorageRequestDestinationXbox {
            pages: DStorageRequestDestinationPagesXbox {
                destination_page_array: std::ptr::null(),
                destination_page_offset: 0,
            },
        },
        destination_size: 64,
        source: DStorageRequestSourceXbox {
            source: payload.as_ptr() as *const c_void,
        },
        source_size: 64,
        intermediate_size: 0,
        cancellation_tag: 0x4007,
        name: std::ptr::null(),
    };

    // 8: Freed/invalid PFN -> E_INVALIDARG.
    let bad_pfn = [0xDEAD_BEEF_usize];
    let req8 = DStorageRequestXbox {
        options: DStorageRequestOptionsXbox::new(1, false, 0, 0, true, false),
        destination: DStorageRequestDestinationXbox {
            pages: DStorageRequestDestinationPagesXbox {
                destination_page_array: bad_pfn.as_ptr(),
                destination_page_offset: 0,
            },
        },
        destination_size: 64,
        source: DStorageRequestSourceXbox {
            source: payload.as_ptr() as *const c_void,
        },
        source_size: 64,
        intermediate_size: 0,
        cancellation_tag: 0x4008,
        name: std::ptr::null(),
    };

    // 9: Misaligned live PFN (base + 1) -> E_INVALIDARG.
    let misaligned_pfn = [(pfns[0] + 1) as usize];
    let req9 = DStorageRequestXbox {
        options: DStorageRequestOptionsXbox::new(1, false, 0, 0, true, false),
        destination: DStorageRequestDestinationXbox {
            pages: DStorageRequestDestinationPagesXbox {
                destination_page_array: misaligned_pfn.as_ptr(),
                destination_page_offset: 0,
            },
        },
        destination_size: 64,
        source: DStorageRequestSourceXbox {
            source: payload.as_ptr() as *const c_void,
        },
        source_size: 64,
        intermediate_size: 0,
        cancellation_tag: 0x4009,
        name: std::ptr::null(),
    };

    unsafe {
        (q_vtbl.enqueue_request)(queue_ptr, &req4);
        (q_vtbl.enqueue_status)(queue_ptr, status_ptr, 4);
        (q_vtbl.enqueue_request)(queue_ptr, &req5);
        (q_vtbl.enqueue_status)(queue_ptr, status_ptr, 5);
        (q_vtbl.enqueue_request)(queue_ptr, &req6);
        (q_vtbl.enqueue_status)(queue_ptr, status_ptr, 6);
        (q_vtbl.enqueue_request)(queue_ptr, &req7);
        (q_vtbl.enqueue_status)(queue_ptr, status_ptr, 7);
        (q_vtbl.enqueue_request)(queue_ptr, &req8);
        (q_vtbl.enqueue_status)(queue_ptr, status_ptr, 8);
        (q_vtbl.enqueue_request)(queue_ptr, &req9);
        (q_vtbl.enqueue_status)(queue_ptr, status_ptr, 9);
        (q_vtbl.submit)(queue_ptr);
    }
    wait_status_complete(st_vtbl, status_ptr, 9);

    assert_eq!(mem_from_phys_raw, payload);
    assert_eq!(mem_from_phys_zlib, payload);
    unsafe {
        let overlap_slice =
            std::slice::from_raw_parts(va_a.cast::<u8>().add(4 * PHYS_PAGE + 256), payload.len());
        assert_eq!(overlap_slice, payload.as_slice());

        assert_eq!((st_vtbl.get_hresult)(status_ptr, 4), S_OK);
        assert_eq!((st_vtbl.get_hresult)(status_ptr, 5), S_OK);
        assert_eq!((st_vtbl.get_hresult)(status_ptr, 6), S_OK);
        assert_eq!((st_vtbl.get_hresult)(status_ptr, 7), E_POINTER);
        assert_eq!((st_vtbl.get_hresult)(status_ptr, 8), E_INVALIDARG);
        assert_eq!((st_vtbl.get_hresult)(status_ptr, 9), E_INVALIDARG);

        let mut err_rec = DStorageErrorRecord::default();
        (q_vtbl.retrieve_error_record)(queue_ptr, &mut err_rec);
        assert_eq!(err_rec.failure_count, 3);
        assert_eq!(err_rec.first_failure_hresult, E_POINTER);
        assert_eq!(err_rec.failed_request_tag, 0x4007);

        let f1 = &*(raw_file as *const ComObject<IDStorageFileVtbl>);
        let f2 = &*(zlib_file as *const ComObject<IDStorageFileVtbl>);
        ((*f1.lp_vtbl).release)(raw_file);
        ((*f2.lp_vtbl).release)(zlib_file);
        (st_vtbl.release)(status_ptr);
        (q_vtbl.close)(queue_ptr);
        (q_vtbl.release)(queue_ptr);
        (f_vtbl.release)(factory_ptr);

        assert_eq!(xmem_free_phys(6, pfns.as_ptr()), 1);
    }
    assert!(ctx.virtual_free(ph_phys, 0, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER));
    assert!(ctx.virtual_free(
        ph_base as usize,
        3 * PHYS_PAGE,
        MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS
    ));
    assert!(ctx.virtual_free(ph_base as usize, 0, MEM_RELEASE));
    assert!(ctx.virtual_free(va_alias as usize, 0, MEM_RELEASE));
    assert!(ctx.virtual_free(va_a as usize, 0, MEM_RELEASE));
}

#[test]
fn dstorage_xbox_request_failed_trace_and_separate_bcpack_budget() {
    use nyxia_hle::register_gamecore_exports;
    use nyxia_hle::trace::{HLE_DSTORAGE_BCPACK_TRACE_LIMIT, HLE_DSTORAGE_FAILURE_TRACE_LIMIT};

    let _lock = TRACE_LOCK.write().unwrap_or_else(|e| e.into_inner());
    let temp = TempDir::new("xs-fail-trace");
    let (ctx, _guard) = enter_temp_kernel(&temp);

    let mut exports = nyxia_hle::ExportRegistry::new();
    register_gamecore_exports(&mut exports);
    let resolve = |name: &str| {
        exports
            .resolve(
                "xmem.dll",
                &nyxia_hle::pe::ImportSymbol::Name {
                    name: name.to_string(),
                    hint: 0,
                },
            )
            .unwrap_or_else(|| panic!("missing xmem!{name}"))
    };
    let xmem_alloc_phys: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(u32, *mut u64, *mut u64) -> i32
    ) = unsafe { std::mem::transmute(resolve("XMemAllocatePhysicalPages")) };
    let xmem_free_phys: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(usize, *const u64) -> i32) =
        unsafe { std::mem::transmute(resolve("XMemFreePhysicalPages")) };

    let mut live_count = 1u64;
    let mut live_pfn = [0u64; 1];
    unsafe {
        assert_eq!(
            xmem_alloc_phys(0, &mut live_count, live_pfn.as_mut_ptr()),
            1
        );
    }

    let mut factory_ptr: *mut c_void = std::ptr::null_mut();
    let mut queue_ptr: *mut c_void = std::ptr::null_mut();
    let desc_x = DStorageQueueDescXbox::default();
    unsafe {
        assert_eq!(
            win64_xcrdapi_dstorage_get_factory(std::ptr::null(), &mut factory_ptr),
            S_OK
        );
    }
    let factory = unsafe { &*(factory_ptr as *const ComObject<IDStorageFactoryX2Vtbl>) };
    let f_vtbl = unsafe { &*factory.lp_vtbl };
    unsafe {
        assert_eq!(
            (f_vtbl.create_queue)(factory_ptr, &desc_x, std::ptr::null(), &mut queue_ptr),
            S_OK
        );
    }
    let q = unsafe { &*(queue_ptr as *const ComObject<IDStorageQueueX2Vtbl>) };
    let q_vtbl = unsafe { &*q.lp_vtbl };

    let src = vec![0x42u8; 65_536 + 64];
    let mut dst = [0u8; 64];
    let dst_pfns = [live_pfn[0] as usize, 0xDEAD_BEE0_usize];
    let bad_pfn = [0xDEAD_BEE0_usize];

    let bcpack_req = DStorageRequestXbox {
        options: DStorageRequestOptionsXbox::new(1, false, 1, 0, false, false),
        destination: DStorageRequestDestinationXbox {
            destination: dst.as_mut_ptr() as *mut c_void,
        },
        destination_size: 64,
        source: DStorageRequestSourceXbox {
            source: src.as_ptr() as *const c_void,
        },
        source_size: 64,
        intermediate_size: 0,
        cancellation_tag: 0x5001,
        name: std::ptr::null(),
    };
    let bad_pfn_req = DStorageRequestXbox {
        options: DStorageRequestOptionsXbox::new(1, false, 0, 0, true, false),
        destination: DStorageRequestDestinationXbox {
            pages: DStorageRequestDestinationPagesXbox {
                destination_page_array: dst_pfns.as_ptr(),
                destination_page_offset: 0x100,
            },
        },
        destination_size: src.len() as u32,
        source: DStorageRequestSourceXbox {
            source: src.as_ptr() as *const c_void,
        },
        source_size: src.len() as u32,
        intermediate_size: 0,
        cancellation_tag: 0x5002,
        name: std::ptr::null(),
    };
    let bad_src_pfn_req = DStorageRequestXbox {
        options: DStorageRequestOptionsXbox::new(0, false, 0, 0, false, true),
        destination: DStorageRequestDestinationXbox {
            destination: dst.as_mut_ptr() as *mut c_void,
        },
        destination_size: 64,
        source: DStorageRequestSourceXbox {
            pages: DStorageRequestSourcePagesXbox {
                source_page_array: bad_pfn.as_ptr(),
                source_page_offset: 0x200,
            },
        },
        source_size: 64,
        intermediate_size: 0,
        cancellation_tag: 0x5003,
        name: std::ptr::null(),
    };

    // 1. Tracing disabled emits zero RequestFailed lines and consumes no budget.
    {
        let _tg = TraceGuard::new(false);
        let done_ev = ctx.create_event(true, false);
        unsafe {
            for _ in 0..(HLE_DSTORAGE_BCPACK_TRACE_LIMIT + 4) {
                (q_vtbl.enqueue_request)(queue_ptr, &bcpack_req);
            }
            (q_vtbl.enqueue_request)(queue_ptr, &bad_pfn_req);
            (q_vtbl.enqueue_set_event)(queue_ptr, done_ev as usize as *mut c_void);
            (q_vtbl.submit)(queue_ptr);
        }
        assert_eq!(ctx.wait_for_single_object(done_ev, 5000), WAIT_OBJECT_0);
        assert!(ctx.close_handle(done_ev).is_ok());
        assert!(recent_hle_calls(256).is_empty());
        let mut err_rec = DStorageErrorRecord::default();
        unsafe {
            (q_vtbl.retrieve_error_record)(queue_ptr, &mut err_rec);
        }
        assert_eq!(
            err_rec.failure_count,
            (HLE_DSTORAGE_BCPACK_TRACE_LIMIT + 5) as u32
        );
        assert_eq!(err_rec.first_failure_hresult, E_NOTIMPL);
    }

    // 2. Exhausting BCPack trace budget must not starve non-BCPack failure traces.
    {
        let _tg = TraceGuard::new(true);
        let done_ev = ctx.create_event(true, false);
        unsafe {
            for _ in 0..(HLE_DSTORAGE_BCPACK_TRACE_LIMIT + 4) {
                (q_vtbl.enqueue_request)(queue_ptr, &bcpack_req);
            }
            (q_vtbl.enqueue_request)(queue_ptr, &bad_pfn_req);
            (q_vtbl.enqueue_request)(queue_ptr, &bad_src_pfn_req);
            (q_vtbl.enqueue_set_event)(queue_ptr, done_ev as usize as *mut c_void);
            (q_vtbl.submit)(queue_ptr);
        }
        assert_eq!(ctx.wait_for_single_object(done_ev, 5000), WAIT_OBJECT_0);
        assert!(ctx.close_handle(done_ev).is_ok());
        let entries = recent_hle_calls(256);
        let bcpack_lines: Vec<&String> = entries
            .iter()
            .filter(|line| {
                line.contains("IDStorageQueueX::RequestFailed(")
                    && line.contains("reason=bcpack_missing_tables")
            })
            .collect();
        let dst_pfn_lines: Vec<&String> = entries
            .iter()
            .filter(|line| {
                line.contains("IDStorageQueueX::RequestFailed(")
                    && line.contains("reason=dst_invalid_pfn")
            })
            .collect();
        let src_pfn_lines: Vec<&String> = entries
            .iter()
            .filter(|line| {
                line.contains("IDStorageQueueX::RequestFailed(")
                    && line.contains("reason=src_invalid_pfn")
            })
            .collect();

        assert_eq!(bcpack_lines.len(), HLE_DSTORAGE_BCPACK_TRACE_LIMIT);
        assert_eq!(dst_pfn_lines.len(), 1);
        assert!(
            dst_pfn_lines[0].contains("detail=0xdeadbee0")
                && dst_pfn_lines[0].contains("dst_page_off=0x100")
                && dst_pfn_lines[0].contains("dst_pfn_count=2")
                && dst_pfn_lines[0].contains(&format!("first_dst_pfn={:#x}", live_pfn[0]))
                && dst_pfn_lines[0].contains("last_dst_pfn=0xdeadbee0")
                && dst_pfn_lines[0].contains("bad_pfn_idx=1"),
            "unexpected dst_invalid_pfn trace line: {}",
            dst_pfn_lines[0]
        );
        assert_eq!(src_pfn_lines.len(), 1);
        assert!(
            src_pfn_lines[0].contains("detail=0xdeadbee0")
                && src_pfn_lines[0].contains("src_phys=true")
                && src_pfn_lines[0].contains("src_page_off=0x200")
                && src_pfn_lines[0].contains("src_pfn_count=1")
                && src_pfn_lines[0].contains("first_src_pfn=0xdeadbee0")
                && src_pfn_lines[0].contains("last_src_pfn=0xdeadbee0")
                && src_pfn_lines[0].contains("bad_pfn_idx=0"),
            "unexpected src_invalid_pfn trace line: {}",
            src_pfn_lines[0]
        );
        assert!(
            HLE_DSTORAGE_FAILURE_TRACE_LIMIT > HLE_DSTORAGE_BCPACK_TRACE_LIMIT,
            "general DirectStorage failure cap should be larger than BCPack cap"
        );
    }

    unsafe {
        assert_eq!(xmem_free_phys(1, live_pfn.as_ptr()), 1);
        (q_vtbl.close)(queue_ptr);
        (q_vtbl.release)(queue_ptr);
        (f_vtbl.release)(factory_ptr);
    }
}

#[test]
fn dstorage_xbox_deferred_page_array_reread_at_submit() {
    use nyxia_hle::register_gamecore_exports;

    const PHYS_PAGE: usize = 64 * 1024;
    const MEM_RESERVE: u32 = 0x2000;
    const MEM_COMMIT: u32 = 0x1000;
    const MEM_RELEASE: u32 = 0x8000;
    const MEM_PHYSICAL: u32 = 0x0040_0000;
    const PAGE_NOACCESS: u32 = 0x01;
    const PAGE_READWRITE: u32 = 0x04;

    let _lock = TRACE_LOCK.write().unwrap_or_else(|e| e.into_inner());
    let temp = TempDir::new("xs-deferred-pfn");
    let (ctx, _guard) = enter_temp_kernel(&temp);

    let mut exports = nyxia_hle::ExportRegistry::new();
    register_gamecore_exports(&mut exports);
    let resolve = |name: &str| {
        exports
            .resolve(
                "xmem.dll",
                &nyxia_hle::pe::ImportSymbol::Name {
                    name: name.to_string(),
                    hint: 0,
                },
            )
            .unwrap_or_else(|| panic!("missing xmem!{name}"))
    };
    let xmem_valloc: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, usize, u32, u64, u32) -> *mut c_void
    ) = unsafe { std::mem::transmute(resolve("XMemVirtualAlloc")) };
    let xmem_alloc_phys: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(u32, *mut u64, *mut u64) -> i32
    ) = unsafe { std::mem::transmute(resolve("XMemAllocatePhysicalPages")) };
    let xmem_free_phys: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(usize, *const u64) -> i32) =
        unsafe { std::mem::transmute(resolve("XMemFreePhysicalPages")) };
    let xmem_map_phys: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, usize, *const u64) -> *mut c_void
    ) = unsafe { std::mem::transmute(resolve("XMemMapPhysicalPages")) };

    let mut page_count = 4u64;
    let mut pfns = [0u64; 4];
    let va_alias = unsafe {
        assert_eq!(xmem_alloc_phys(0, &mut page_count, pfns.as_mut_ptr()), 1);
        xmem_valloc(
            std::ptr::null_mut(),
            4 * PHYS_PAGE,
            MEM_RESERVE | MEM_PHYSICAL,
            0,
            PAGE_NOACCESS,
        )
    };
    assert!(!va_alias.is_null());
    unsafe {
        assert_eq!(xmem_map_phys(va_alias, 4, pfns.as_ptr()), va_alias);
    }

    let mut factory_ptr: *mut c_void = std::ptr::null_mut();
    let mut status_ptr: *mut c_void = std::ptr::null_mut();
    let mut queue_ptr: *mut c_void = std::ptr::null_mut();
    let desc_x = DStorageQueueDescXbox::default();
    unsafe {
        assert_eq!(
            win64_xcrdapi_dstorage_get_factory(std::ptr::null(), &mut factory_ptr),
            S_OK
        );
    }
    let factory = unsafe { &*(factory_ptr as *const ComObject<IDStorageFactoryX2Vtbl>) };
    let f_vtbl = unsafe { &*factory.lp_vtbl };
    unsafe {
        assert_eq!(
            (f_vtbl.create_status_array)(
                factory_ptr,
                8,
                std::ptr::null(),
                std::ptr::null(),
                &mut status_ptr
            ),
            S_OK
        );
        assert_eq!(
            (f_vtbl.create_queue)(factory_ptr, &desc_x, std::ptr::null(), &mut queue_ptr),
            S_OK
        );
    }
    let q = unsafe { &*(queue_ptr as *const ComObject<IDStorageQueueX2Vtbl>) };
    let q_vtbl = unsafe { &*q.lp_vtbl };
    let st = unsafe { &*(status_ptr as *const ComObject<IDStorageStatusArrayVtbl>) };
    let st_vtbl = unsafe { &*st.lp_vtbl };

    let payload_small: Vec<u8> = (0..1024usize).map(|i| (i * 31 + 7) as u8).collect();
    let src_offset = 512usize;
    let payload_src: Vec<u8> = (0..512usize).map(|i| ((i * 19) ^ 0x5C) as u8).collect();
    unsafe {
        std::ptr::copy_nonoverlapping(
            payload_src.as_ptr(),
            va_alias.cast::<u8>().add(PHYS_PAGE + src_offset),
            payload_src.len(),
        );
    }

    let multi_offset = PHYS_PAGE - 128;
    let payload_multi: Vec<u8> = (0..512usize).map(|i| ((i * 41) ^ 0x33) as u8).collect();

    // 0: DestinationPageArray = [0] at EnqueueRequest, populated before Submit -> S_OK.
    let mut deferred_dst = [0usize];
    let deferred_dst_ptr = deferred_dst.as_mut_ptr();
    let req_dst = DStorageRequestXbox {
        options: DStorageRequestOptionsXbox::new(1, false, 0, 0, true, false),
        destination: DStorageRequestDestinationXbox {
            pages: DStorageRequestDestinationPagesXbox {
                destination_page_array: deferred_dst_ptr,
                destination_page_offset: 256,
            },
        },
        destination_size: payload_small.len() as u32,
        source: DStorageRequestSourceXbox {
            source: payload_small.as_ptr() as *const c_void,
        },
        source_size: payload_small.len() as u32,
        intermediate_size: 0,
        cancellation_tag: 0x6000,
        name: std::ptr::null(),
    };

    // 1: SourcePageArray = [0] at EnqueueRequest, populated before Submit -> S_OK.
    let mut deferred_src = [0usize];
    let deferred_src_ptr = deferred_src.as_mut_ptr();
    let mut dst_from_src = vec![0u8; payload_src.len()];
    let req_src = DStorageRequestXbox {
        options: DStorageRequestOptionsXbox::new(0, false, 0, 0, false, true),
        destination: DStorageRequestDestinationXbox {
            destination: dst_from_src.as_mut_ptr() as *mut c_void,
        },
        destination_size: payload_src.len() as u32,
        source: DStorageRequestSourceXbox {
            pages: DStorageRequestSourcePagesXbox {
                source_page_array: deferred_src_ptr,
                source_page_offset: src_offset as u16,
            },
        },
        source_size: payload_src.len() as u32,
        intermediate_size: 0,
        cancellation_tag: 0x6001,
        name: std::ptr::null(),
    };

    // 2: Multi-page DestinationPageArray = [valid, 0] at EnqueueRequest, index 1 populated before Submit.
    let mut deferred_multi = [pfns[2] as usize, 0usize];
    let deferred_multi_ptr = deferred_multi.as_mut_ptr();
    let req_multi = DStorageRequestXbox {
        options: DStorageRequestOptionsXbox::new(1, false, 0, 0, true, false),
        destination: DStorageRequestDestinationXbox {
            pages: DStorageRequestDestinationPagesXbox {
                destination_page_array: deferred_multi_ptr,
                destination_page_offset: multi_offset as u16,
            },
        },
        destination_size: payload_multi.len() as u32,
        source: DStorageRequestSourceXbox {
            source: payload_multi.as_ptr() as *const c_void,
        },
        source_size: payload_multi.len() as u32,
        intermediate_size: 0,
        cancellation_tag: 0x6002,
        name: std::ptr::null(),
    };

    // 3: DestinationPageArray still [0] at Submit -> E_INVALIDARG (dst_invalid_pfn, detail=0x0).
    let still_zero = [0usize];
    let req_still_zero = DStorageRequestXbox {
        options: DStorageRequestOptionsXbox::new(1, false, 0, 0, true, false),
        destination: DStorageRequestDestinationXbox {
            pages: DStorageRequestDestinationPagesXbox {
                destination_page_array: still_zero.as_ptr(),
                destination_page_offset: 0,
            },
        },
        destination_size: 64,
        source: DStorageRequestSourceXbox {
            source: payload_small.as_ptr() as *const c_void,
        },
        source_size: 64,
        intermediate_size: 0,
        cancellation_tag: 0x6003,
        name: std::ptr::null(),
    };

    // 4: DestinationPageArray = [0] at Enqueue, replaced with dead PFN before Submit -> trace reflects refreshed PFN.
    let mut updated_bad = [0usize];
    let updated_bad_ptr = updated_bad.as_mut_ptr();
    let req_updated_bad = DStorageRequestXbox {
        options: DStorageRequestOptionsXbox::new(1, false, 0, 0, true, false),
        destination: DStorageRequestDestinationXbox {
            pages: DStorageRequestDestinationPagesXbox {
                destination_page_array: updated_bad_ptr,
                destination_page_offset: 0,
            },
        },
        destination_size: 64,
        source: DStorageRequestSourceXbox {
            source: payload_small.as_ptr() as *const c_void,
        },
        source_size: 64,
        intermediate_size: 0,
        cancellation_tag: 0x6004,
        name: std::ptr::null(),
    };

    // 5: Tracked guest VirtualAlloc page array protected to PAGE_NOACCESS before Submit -> fail closed.
    let guest_arr = ctx.virtual_alloc(0, 4096, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    assert_ne!(guest_arr, 0, "alloc guest page array");
    let guest_arr_ptr = guest_arr as *mut usize;
    unsafe {
        std::ptr::write(guest_arr_ptr, 0);
    }
    let req_protected = DStorageRequestXbox {
        options: DStorageRequestOptionsXbox::new(1, false, 0, 0, true, false),
        destination: DStorageRequestDestinationXbox {
            pages: DStorageRequestDestinationPagesXbox {
                destination_page_array: guest_arr_ptr,
                destination_page_offset: 0,
            },
        },
        destination_size: 64,
        source: DStorageRequestSourceXbox {
            source: payload_small.as_ptr() as *const c_void,
        },
        source_size: 64,
        intermediate_size: 0,
        cancellation_tag: 0x6005,
        name: std::ptr::null(),
    };

    {
        let _tg = TraceGuard::new(true);
        unsafe {
            (q_vtbl.enqueue_request)(queue_ptr, &req_dst);
            (q_vtbl.enqueue_status)(queue_ptr, status_ptr, 0);
            (q_vtbl.enqueue_request)(queue_ptr, &req_src);
            (q_vtbl.enqueue_status)(queue_ptr, status_ptr, 1);
            (q_vtbl.enqueue_request)(queue_ptr, &req_multi);
            (q_vtbl.enqueue_status)(queue_ptr, status_ptr, 2);
            (q_vtbl.enqueue_request)(queue_ptr, &req_still_zero);
            (q_vtbl.enqueue_status)(queue_ptr, status_ptr, 3);
            (q_vtbl.enqueue_request)(queue_ptr, &req_updated_bad);
            (q_vtbl.enqueue_status)(queue_ptr, status_ptr, 4);
            (q_vtbl.enqueue_request)(queue_ptr, &req_protected);
            (q_vtbl.enqueue_status)(queue_ptr, status_ptr, 5);
        }

        // Populate deferred arrays after EnqueueRequest and before Submit via the same raw
        // pointers passed to `EnqueueRequest` so aliasing stays sound under strict provenance.
        unsafe {
            std::ptr::write(deferred_dst_ptr, pfns[0] as usize);
            std::ptr::write(deferred_src_ptr, pfns[1] as usize);
            std::ptr::write(deferred_multi_ptr.add(1), pfns[3] as usize);
            std::ptr::write(updated_bad_ptr, 0xCAFE_BAB0_usize);
            // Write valid PFN into tracked array, then revoke CPU read access before Submit.
            std::ptr::write(guest_arr_ptr, pfns[0] as usize);
        }
        ctx.virtual_protect(guest_arr, 4096, PAGE_NOACCESS)
            .expect("protect guest page array");

        unsafe {
            (q_vtbl.submit)(queue_ptr);
        }
        wait_status_complete(st_vtbl, status_ptr, 5);

        let entries = recent_hle_calls(64);
        let fail_lines: Vec<&String> = entries
            .iter()
            .filter(|line| line.contains("IDStorageQueueX::RequestFailed("))
            .collect();
        assert_eq!(
            fail_lines.len(),
            3,
            "unexpected fail traces: {fail_lines:?}"
        );
        assert!(
            fail_lines[0].contains("reason=dst_invalid_pfn")
                && fail_lines[0].contains("detail=0x0")
                && fail_lines[0].contains("first_dst_pfn=0x0")
                && fail_lines[0].contains("bad_pfn_idx=0"),
            "unexpected still-zero trace: {}",
            fail_lines[0]
        );
        assert!(
            fail_lines[1].contains("reason=dst_invalid_pfn")
                && fail_lines[1].contains("detail=0xcafebab0")
                && fail_lines[1].contains("first_dst_pfn=0xcafebab0")
                && fail_lines[1].contains("last_dst_pfn=0xcafebab0")
                && fail_lines[1].contains("bad_pfn_idx=0"),
            "unexpected updated-bad trace: {}",
            fail_lines[1]
        );
        assert!(
            fail_lines[2].contains("reason=dst_invalid_pfn")
                && fail_lines[2].contains("detail=0x0")
                && fail_lines[2].contains("bad_pfn_idx=0"),
            "unexpected protected-array trace: {}",
            fail_lines[2]
        );
    }

    unsafe {
        assert_eq!((st_vtbl.get_hresult)(status_ptr, 0), S_OK);
        assert_eq!((st_vtbl.get_hresult)(status_ptr, 1), S_OK);
        assert_eq!((st_vtbl.get_hresult)(status_ptr, 2), S_OK);
        assert_eq!((st_vtbl.get_hresult)(status_ptr, 3), E_INVALIDARG);
        assert_eq!((st_vtbl.get_hresult)(status_ptr, 4), E_INVALIDARG);
        assert_eq!((st_vtbl.get_hresult)(status_ptr, 5), E_INVALIDARG);

        let dst_slice =
            std::slice::from_raw_parts(va_alias.cast::<u8>().add(256), payload_small.len());
        assert_eq!(dst_slice, payload_small.as_slice());
        assert_eq!(dst_from_src, payload_src);
        let multi_slice = std::slice::from_raw_parts(
            va_alias.cast::<u8>().add(2 * PHYS_PAGE + multi_offset),
            payload_multi.len(),
        );
        assert_eq!(multi_slice, payload_multi.as_slice());

        let mut err_rec = DStorageErrorRecord::default();
        (q_vtbl.retrieve_error_record)(queue_ptr, &mut err_rec);
        assert_eq!(err_rec.failure_count, 3);
        assert_eq!(err_rec.first_failure_hresult, E_INVALIDARG);
        assert_eq!(err_rec.failed_request_tag, 0x6003);

        assert_eq!(xmem_free_phys(4, pfns.as_ptr()), 1);
        (st_vtbl.release)(status_ptr);
        (q_vtbl.close)(queue_ptr);
        (q_vtbl.release)(queue_ptr);
        (f_vtbl.release)(factory_ptr);
    }
    assert!(ctx.virtual_free(guest_arr, 0, MEM_RELEASE));
    assert!(ctx.virtual_free(va_alias as usize, 0, MEM_RELEASE));
}
