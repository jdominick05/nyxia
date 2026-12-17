use std::ffi::c_void;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use nyxia_hle::dstorage::{
    ByHandleFileInformation, DSTORAGE_REQUEST_DESTINATION_MEMORY, DSTORAGE_REQUEST_SOURCE_MEMORY,
    DStorageDestination, DStorageDestinationMemory, DStorageErrorRecord, DStoragePriorityStats,
    DStorageQueueDesc, DStorageQueueDesc1, DStorageQueueDescXbox, DStorageQueueInfo1,
    DStorageQueueInfoXbox, DStorageRequest, DStorageRequestOptions, DStorageSource,
    DStorageSourceMemory, DStorageStats, IDStorageFactoryVtbl, IDStorageFactoryX2Vtbl,
    IDStorageFileVtbl, IDStorageQueueX2Vtbl, IDStorageStatusArrayVtbl, IID_IDSTORAGE_FACTORY,
    IID_IDSTORAGE_FACTORY_X, IID_IDSTORAGE_FACTORY_X1, IID_IDSTORAGE_FACTORY_X2, IID_IUNKNOWN,
    win64_dstorage_get_factory, win64_xcrdapi_dstorage_get_factory,
};
use nyxia_hle::gamecore::win64_game_input_create;
use nyxia_hle::gdk::{E_NOINTERFACE, S_OK};
use nyxia_hle::kernel::{WAIT_OBJECT_0, WAIT_TIMEOUT};
use nyxia_hle::{
    KernelContext, clear_hle_trace, hle_trace_stderr_enabled, recent_hle_calls,
    set_hle_trace_stderr,
};
use nyxia_os::{default_clock, default_memory};
use nyxia_vfs::{LooseDirVfs, TitleVfs};

static TRACE_LOCK: Mutex<()> = Mutex::new(());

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
    query_interface:
        unsafe extern "win64" fn(this: *mut c_void, riid: *const u8, ppv: *mut *mut c_void) -> i32,
    add_ref: unsafe extern "win64" fn(this: *mut c_void) -> u32,
    release: unsafe extern "win64" fn(this: *mut c_void) -> u32,
    get_current_timestamp: unsafe extern "win64" fn(this: *mut c_void) -> u64,
    get_current_reading: unsafe extern "win64" fn(
        this: *mut c_void,
        input_kind: u32,
        device: *mut c_void,
        reading: *mut *mut c_void,
    ) -> i32,
    get_next_reading: usize,
    get_previous_reading: usize,
    get_temporal_reading: usize,
    register_reading_callback: unsafe extern "win64" fn(
        this: *mut c_void,
        dev: *mut c_void,
        kind: u32,
        threshold: f32,
        ctx: *mut c_void,
        cb: usize,
        token: *mut u64,
    ) -> i32,
    register_device_callback: unsafe extern "win64" fn(
        this: *mut c_void,
        dev: *mut c_void,
        kind: u32,
        status: u32,
        enum_kind: u32,
        ctx: *mut c_void,
        cb: usize,
        token: *mut u64,
    ) -> i32,
    register_system_button_callback: unsafe extern "win64" fn(
        this: *mut c_void,
        dev: *mut c_void,
        mask: u32,
        ctx: *mut c_void,
        cb: usize,
        token: *mut u64,
    ) -> i32,
    register_keyboard_layout_callback: usize,
    stop_callback: usize,
    unregister_callback: usize,
    create_dispatcher: unsafe extern "win64" fn(this: *mut c_void, out: *mut *mut c_void) -> i32,
    create_aggregate_device: usize,
    find_device_from_id: usize,
    find_device_from_object: usize,
    find_device_from_platform_handle: usize,
    find_device_from_platform_string: usize,
    enable_oem_device_support: usize,
    set_focus_policy: unsafe extern "win64" fn(this: *mut c_void, policy: u32),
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
        unsafe extern "win64" fn(*const u8, *mut *mut c_void) -> i32,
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
        let req = DStorageRequest {
            options: DStorageRequestOptions::new(
                DSTORAGE_REQUEST_SOURCE_MEMORY,
                DSTORAGE_REQUEST_DESTINATION_MEMORY,
                0,
            ),
            source: DStorageSource {
                memory: DStorageSourceMemory {
                    source: src_buf.as_ptr() as *const c_void,
                    size: src_buf.len() as u32,
                },
            },
            destination: DStorageDestination {
                memory: DStorageDestinationMemory {
                    buffer: dst_buf.as_mut_ptr() as *mut c_void,
                    size: dst_buf.len() as u32,
                },
            },
            uncompressed_size: dst_buf.len() as u32,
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
    let _lock = TRACE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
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
            let req = DStorageRequest {
                options: DStorageRequestOptions::new(
                    DSTORAGE_REQUEST_SOURCE_MEMORY,
                    DSTORAGE_REQUEST_DESTINATION_MEMORY,
                    0,
                ),
                source: DStorageSource {
                    memory: DStorageSourceMemory {
                        source: src_buf.as_ptr() as *const c_void,
                        size: 4,
                    },
                },
                destination: DStorageDestination {
                    memory: DStorageDestinationMemory {
                        buffer: dst_buf.as_mut_ptr() as *mut c_void,
                        size: 4,
                    },
                },
                uncompressed_size: 4,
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
                    0x0008_0000,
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
            "IDStorageQueue::EnqueueRequest(",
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
            "IGameInput::RegisterDeviceCallback(",
            "IGameInput::RegisterReadingCallback(",
            "IGameInput::RegisterSystemButtonCallback(",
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

    // Submit a failing request (unsupported compression format -> E_NOTIMPL).
    let mut dst_buf = [0u8; 16];
    let bad_req = DStorageRequest {
        options: DStorageRequestOptions::new(
            DSTORAGE_REQUEST_SOURCE_MEMORY,
            DSTORAGE_REQUEST_DESTINATION_MEMORY,
            1,
        ),
        source: DStorageSource {
            memory: DStorageSourceMemory {
                source: std::ptr::null(),
                size: 16,
            },
        },
        destination: DStorageDestination {
            memory: DStorageDestinationMemory {
                buffer: dst_buf.as_mut_ptr() as *mut c_void,
                size: 16,
            },
        },
        uncompressed_size: 16,
        cancellation_tag: 0xBAD1,
        name: std::ptr::null(),
    };
    unsafe {
        (q_vtbl.enqueue_request)(queue_ptr, &bad_req);
        (q_vtbl.submit)(queue_ptr);
    }

    // Event is now signalled (WAIT_OBJECT_0).
    assert_eq!(ctx.wait_for_single_object(ev as u64, 0), WAIT_OBJECT_0);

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

    // Submit a failing request BEFORE calling GetErrorEvent().
    let mut dst_buf = [0u8; 8];
    let bad_req = DStorageRequest {
        options: DStorageRequestOptions::new(
            DSTORAGE_REQUEST_SOURCE_MEMORY,
            DSTORAGE_REQUEST_DESTINATION_MEMORY,
            1,
        ),
        source: DStorageSource {
            memory: DStorageSourceMemory {
                source: std::ptr::null(),
                size: 8,
            },
        },
        destination: DStorageDestination {
            memory: DStorageDestinationMemory {
                buffer: dst_buf.as_mut_ptr() as *mut c_void,
                size: 8,
            },
        },
        uncompressed_size: 8,
        cancellation_tag: 0xBAD2,
        name: std::ptr::null(),
    };
    unsafe {
        (q_vtbl.enqueue_request)(queue_ptr, &bad_req);
        (q_vtbl.submit)(queue_ptr);
    }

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
    assert_eq!(ctx.wait_for_single_object(ev2 as u64, 0), WAIT_OBJECT_0);

    assert!(ctx.close_handle(ev2 as u64).is_ok());
    unsafe {
        (q_vtbl.close)(queue_ptr);
        (q_vtbl.release)(queue_ptr);
        (f_vtbl.release)(factory_ptr);
    }
}
