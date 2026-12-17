use std::ffi::c_void;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use nyxia_hle::dstorage::{
    ByHandleFileInformation, DSTORAGE_REQUEST_DESTINATION_MEMORY, DSTORAGE_REQUEST_SOURCE_MEMORY,
    DStorageDestination, DStorageDestinationMemory, DStorageErrorRecord, DStoragePriorityStats,
    DStorageQueueDesc, DStorageQueueDesc1, DStorageQueueInfo, DStorageRequest,
    DStorageRequestOptions, DStorageSource, DStorageSourceMemory, DStorageStats,
    IDStorageFactoryVtbl, IDStorageFileVtbl, IDStorageQueueVtbl, IDStorageStatusArrayVtbl,
    IID_IDSTORAGE_FACTORY, IID_IDSTORAGE_FACTORY_X, IID_IDSTORAGE_FACTORY_X1,
    IID_IDSTORAGE_FACTORY_X2, IID_IUNKNOWN, win64_dstorage_get_factory,
};
use nyxia_hle::gamecore::win64_game_input_create;
use nyxia_hle::gdk::{E_NOINTERFACE, E_POINTER, S_OK};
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
fn dstorage_x_struct_layouts_match_gdk() {
    assert_eq!(std::mem::size_of::<DStoragePriorityStats>(), 48);
    assert_eq!(std::mem::size_of::<DStorageStats>(), 256);
    assert_eq!(
        std::mem::offset_of!(DStorageQueueDesc1, source_type),
        std::mem::offset_of!(DStorageQueueDesc, source_type)
    );
    assert_eq!(
        std::mem::offset_of!(DStorageQueueDesc1, capacity),
        std::mem::offset_of!(DStorageQueueDesc, capacity)
    );
    assert_eq!(
        std::mem::offset_of!(DStorageQueueDesc1, priority),
        std::mem::offset_of!(DStorageQueueDesc, priority)
    );
    assert_eq!(
        std::mem::offset_of!(DStorageQueueDesc1, name),
        std::mem::offset_of!(DStorageQueueDesc, name)
    );
    assert_eq!(
        std::mem::offset_of!(DStorageQueueDesc1, device),
        std::mem::offset_of!(DStorageQueueDesc, device)
    );
    assert!(std::mem::size_of::<DStorageQueueDesc1>() > std::mem::size_of::<DStorageQueueDesc>());
}

#[test]
fn dstorage_factory_x_x1_x2_methods_and_query_interface() {
    let temp = TempDir::new("factory-x");
    let (_ctx, _guard) = enter_temp_kernel(&temp);

    for iid in [
        IID_IDSTORAGE_FACTORY,
        IID_IDSTORAGE_FACTORY_X,
        IID_IDSTORAGE_FACTORY_X1,
        IID_IDSTORAGE_FACTORY_X2,
    ] {
        let mut factory_ptr: *mut c_void = std::ptr::null_mut();
        unsafe {
            assert_eq!(
                win64_dstorage_get_factory(iid.as_ptr(), &mut factory_ptr),
                S_OK
            );
        }
        assert!(!factory_ptr.is_null());

        let factory = unsafe { &*(factory_ptr as *const ComObject<IDStorageFactoryVtbl>) };
        let vtbl = unsafe { &*factory.lp_vtbl };

        // QueryInterface for IUnknown and all Factory / X / X1 / X2 IIDs succeeds.
        for q_iid in [
            IID_IUNKNOWN,
            IID_IDSTORAGE_FACTORY,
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

        // Unknown IID returns E_NOINTERFACE and clears ppv.
        let unknown_iid = [0x11u8; 16];
        let mut bad_ptr: *mut c_void = factory_ptr;
        unsafe {
            assert_eq!(
                (vtbl.query_interface)(factory_ptr, unknown_iid.as_ptr(), &mut bad_ptr),
                E_NOINTERFACE
            );
        }
        assert!(bad_ptr.is_null());

        // SetCpuAffinity returns S_OK.
        unsafe {
            assert_eq!((vtbl.set_cpu_affinity)(factory_ptr, 0xFF), S_OK);
        }

        // GetStats null-checks stats and zeroes non-zero sentinel struct.
        unsafe {
            assert_eq!(
                (vtbl.get_stats)(factory_ptr, std::ptr::null_mut()),
                E_POINTER
            );
        }
        let mut stats = DStorageStats {
            priority_stats: [DStoragePriorityStats {
                pending_count: 0xDEAD_BEEF,
                in_flight_count: 42,
                completed_count: 99,
                canceled_count: 7,
                total_bytes_read: 1234,
                total_bytes_decompressed: 5678,
            }; 4],
            reserved: [0xCAFE_BABE; 8],
        };
        unsafe {
            assert_eq!((vtbl.get_stats)(factory_ptr, &mut stats), S_OK);
        }
        assert_eq!(stats, DStorageStats::default());

        // CreateQueue1 creates a working queue.
        let desc1 = DStorageQueueDesc1 {
            source_type: DSTORAGE_REQUEST_SOURCE_MEMORY,
            capacity: 64,
            priority: 1,
            disable_auto_submit: 1,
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

        let queue = unsafe { &*(queue_ptr as *const ComObject<IDStorageQueueVtbl>) };
        let q_vtbl = unsafe { &*queue.lp_vtbl };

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

    // 1. Verify zero COM method traces are emitted when stderr tracing is disabled.
    {
        let _tg = TraceGuard::new(false);

        let mut factory_ptr: *mut c_void = std::ptr::null_mut();
        unsafe {
            assert_eq!(
                win64_dstorage_get_factory(IID_IDSTORAGE_FACTORY_X2.as_ptr(), &mut factory_ptr),
                S_OK
            );
        }
        // DStorageGetFactory itself always records to the ring buffer; clear before COM calls.
        let initial = recent_hle_calls(16);
        assert!(
            initial
                .iter()
                .any(|e| e.contains("{62959D11-D45F-4884-A0A3-F7862EA243AE}")),
            "expected formatted IID_IDSTORAGE_FACTORY_X2 in {initial:?}"
        );
        clear_hle_trace();

        let factory = unsafe { &*(factory_ptr as *const ComObject<IDStorageFactoryVtbl>) };
        let f_vtbl = unsafe { &*factory.lp_vtbl };

        let mut qi_ptr: *mut c_void = std::ptr::null_mut();
        let mut stats = DStorageStats::default();
        let mut queue_ptr: *mut c_void = std::ptr::null_mut();
        let desc = DStorageQueueDesc::default();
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
            assert_eq!((f_vtbl.set_cpu_affinity)(factory_ptr, 1), S_OK);
            assert_eq!((f_vtbl.get_stats)(factory_ptr, &mut stats), S_OK);
            assert_eq!(
                (f_vtbl.create_queue)(factory_ptr, &desc, std::ptr::null(), &mut queue_ptr),
                S_OK
            );
            let q = &*(queue_ptr as *const ComObject<IDStorageQueueVtbl>);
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
                win64_dstorage_get_factory(std::ptr::null(), &mut factory_ptr),
                S_OK
            );
        }

        let factory = unsafe { &*(factory_ptr as *const ComObject<IDStorageFactoryVtbl>) };
        let f_vtbl = unsafe { &*factory.lp_vtbl };

        let mut qi_ptr: *mut c_void = std::ptr::null_mut();
        let mut queue_ptr: *mut c_void = std::ptr::null_mut();
        let mut queue1_ptr: *mut c_void = std::ptr::null_mut();
        let mut file_ptr: *mut c_void = std::ptr::null_mut();
        let mut status_ptr: *mut c_void = std::ptr::null_mut();
        let mut stats = DStorageStats::default();

        let desc = DStorageQueueDesc::default();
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
                (f_vtbl.create_queue)(factory_ptr, &desc, std::ptr::null(), &mut queue_ptr),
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
            assert_eq!((f_vtbl.set_cpu_affinity)(factory_ptr, 0xF), S_OK);
            assert_eq!((f_vtbl.get_stats)(factory_ptr, &mut stats), S_OK);

            // IDStorageFile methods
            let file = &*(file_ptr as *const ComObject<IDStorageFileVtbl>);
            let mut file_info = ByHandleFileInformation::default();
            assert_eq!(
                ((*file.lp_vtbl).get_file_information)(file_ptr, &mut file_info),
                S_OK
            );
            ((*file.lp_vtbl).close)(file_ptr);
            ((*file.lp_vtbl).release)(file_ptr);

            // IDStorageQueue methods
            let q = &*(queue_ptr as *const ComObject<IDStorageQueueVtbl>);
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
            let mut err_rec = DStorageErrorRecord::default();
            ((*q.lp_vtbl).retrieve_error_record)(queue_ptr, &mut err_rec);
            let mut q_info = DStorageQueueInfo {
                desc,
                empty_slot_count: 0,
                request_count_until_auto_submit: 0,
            };
            ((*q.lp_vtbl).query)(queue_ptr, &mut q_info);
            ((*q.lp_vtbl).close)(queue_ptr);
            ((*q.lp_vtbl).release)(queue_ptr);

            let q1 = &*(queue1_ptr as *const ComObject<IDStorageQueueVtbl>);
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
            "DStorageGetFactory(riid=<null>",
            "IDStorageFactory::QueryInterface(riid={C74C2A5B-1E43-46A5-A224-9116358E1118})",
            "IDStorageFactory::CreateQueue(",
            "IDStorageFactoryX1::CreateQueue1(",
            "IDStorageFactory::OpenFile(path=\"sample.bin\"",
            "IDStorageFactory::CreateStatusArray(",
            "IDStorageFactory::SetDebugFlags(",
            "IDStorageFactory::SetStagingBufferSize(",
            "IDStorageFactoryX::SetCpuAffinity(",
            "IDStorageFactoryX::GetStats(",
            "IDStorageFile::GetFileInformation(",
            "IDStorageFile::Close(",
            "IDStorageQueue::EnqueueRequest(",
            "IDStorageQueue::EnqueueStatus(",
            "IDStorageQueue::EnqueueSignal(",
            "IDStorageQueue::EnqueueSetEvent(",
            "IDStorageQueue::Submit(",
            "IDStorageQueue::RetrieveErrorRecord(",
            "IDStorageQueue::Query(",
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
