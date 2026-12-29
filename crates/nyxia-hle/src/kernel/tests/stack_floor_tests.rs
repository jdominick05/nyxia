use nyxia_os::{MemoryProtection, ThreadConfig, VirtualRegion};

use super::memory::*;

use super::*;
use std::ffi::c_void;
use std::path::PathBuf;

use crate::dstorage::{
    DStorageQueueDescXbox, DStorageRequestDestinationXbox, DStorageRequestOptionsXbox,
    DStorageRequestSourceXbox, DStorageRequestXbox, IDStorageFactoryX2Vtbl, IDStorageQueueX2Vtbl,
    IDStorageStatusArrayVtbl, win64_xcrdapi_dstorage_get_factory,
};
use crate::gdk::S_OK;
use nyxia_os::{default_clock, default_memory};
use nyxia_vfs::LooseDirVfs;

#[repr(C)]
struct ComObject<V> {
    lp_vtbl: *const V,
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(label: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(1);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "nyxia-stack-floor-{label}-{}-{id}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn effective_guest_thread_stack_size_enforces_minimum_floor() {
    assert_eq!(
        effective_guest_thread_stack_size(0),
        MIN_GUEST_THREAD_STACK_BYTES
    );
    assert_eq!(
        effective_guest_thread_stack_size(64 * 1024),
        MIN_GUEST_THREAD_STACK_BYTES
    );
    assert_eq!(
        effective_guest_thread_stack_size(2 * 1024 * 1024),
        2 * 1024 * 1024
    );
    assert_eq!(
        effective_guest_thread_stack_size(4 * 1024 * 1024),
        4 * 1024 * 1024
    );
}

#[test]
fn small_requested_guest_stack_survives_dstorage_zlib_submit() {
    let _tlock = crate::dstorage::lock_and_reset_telemetry_for_test();
    use std::io::Write;

    let payload: Vec<u8> = (0..4096u32).map(|i| ((i * 37) ^ (i >> 2)) as u8).collect();
    let mut enc = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
    enc.write_all(&payload).unwrap();
    let compressed = enc.finish().unwrap();

    let temp = TempDir::new("dstorage-zlib");
    let vfs = Arc::new(LooseDirVfs::open(&temp.0).unwrap());
    let ctx = KernelContext::new(vfs, default_memory().into(), default_clock().into());

    let cfg = ThreadConfig {
        stack_size: Some(effective_guest_thread_stack_size(64 * 1024)),
        ..Default::default()
    };

    let ctx_child = Arc::clone(&ctx);
    let handle = default_thread()
        .spawn(
            cfg,
            Box::new(move || {
                let _guard = KernelContext::enter(&ctx_child);

                let mut factory_ptr: *mut c_void = std::ptr::null_mut();
                // SAFETY: output pointer is valid and aligned.
                unsafe {
                    assert_eq!(
                        win64_xcrdapi_dstorage_get_factory(std::ptr::null(), &mut factory_ptr),
                        S_OK
                    );
                }
                let factory =
                    // SAFETY: factory creation returned S_OK with a valid COM pointer.
                    unsafe { &*(factory_ptr as *const ComObject<IDStorageFactoryX2Vtbl>) };
                let f_vtbl = unsafe { &*factory.lp_vtbl };

                let mut status_ptr: *mut c_void = std::ptr::null_mut();
                let mut queue_ptr: *mut c_void = std::ptr::null_mut();
                let desc_x = DStorageQueueDescXbox::default();
                unsafe {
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
                    assert_eq!(
                        (f_vtbl.create_queue)(
                            factory_ptr,
                            &desc_x,
                            std::ptr::null(),
                            &mut queue_ptr
                        ),
                        S_OK
                    );
                }

                let q = unsafe { &*(queue_ptr as *const ComObject<IDStorageQueueX2Vtbl>) };
                let q_vtbl = unsafe { &*q.lp_vtbl };
                let st = unsafe { &*(status_ptr as *const ComObject<IDStorageStatusArrayVtbl>) };
                let st_vtbl = unsafe { &*st.lp_vtbl };

                let mut dst = vec![0u8; payload.len()];
                let req = DStorageRequestXbox {
                    options: DStorageRequestOptionsXbox::new(1, true, 0, 0, false, false),
                    destination: DStorageRequestDestinationXbox {
                        destination: dst.as_mut_ptr() as *mut c_void,
                    },
                    destination_size: dst.len() as u32,
                    source: DStorageRequestSourceXbox {
                        source: compressed.as_ptr() as *const c_void,
                    },
                    source_size: compressed.len() as u32,
                    intermediate_size: 0,
                    cancellation_tag: 0x355,
                    name: std::ptr::null(),
                };

                unsafe {
                    (q_vtbl.enqueue_request)(queue_ptr, &req);
                    (q_vtbl.enqueue_status)(queue_ptr, status_ptr, 0);
                    (q_vtbl.submit)(queue_ptr);
                    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
                    while !(st_vtbl.is_complete)(status_ptr, 0) {
                        assert!(
                            std::time::Instant::now() < deadline,
                            "timed out waiting for DirectStorage status slot 0"
                        );
                        std::thread::yield_now();
                    }
                    assert_eq!((st_vtbl.get_hresult)(status_ptr, 0), S_OK);
                    assert_eq!(dst, payload);

                    (st_vtbl.release)(status_ptr);
                    (q_vtbl.close)(queue_ptr);
                    (q_vtbl.release)(queue_ptr);
                    (f_vtbl.release)(factory_ptr);
                }
            }),
        )
        .expect("spawn guest-floor worker thread");

    handle
        .join()
        .expect("worker thread completed without overflow");
}

struct CountingHostMemory {
    inner: Box<dyn HostMemory>,
    decommit_calls: std::sync::atomic::AtomicUsize,
}

impl CountingHostMemory {
    fn new(inner: Box<dyn HostMemory>) -> Self {
        Self {
            inner,
            decommit_calls: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    fn decommit_calls(&self) -> usize {
        self.decommit_calls.load(Ordering::SeqCst)
    }
}

impl HostMemory for CountingHostMemory {
    fn page_size(&self) -> usize {
        self.inner.page_size()
    }

    fn allocation_granularity(&self) -> usize {
        self.inner.allocation_granularity()
    }

    fn reserve(&self, size: usize, alignment: usize) -> nyxia_os::OsResult<VirtualRegion> {
        self.inner.reserve(size, alignment)
    }

    fn reserve_at(
        &self,
        preferred_base: Option<usize>,
        size: usize,
        alignment: usize,
    ) -> nyxia_os::OsResult<VirtualRegion> {
        self.inner.reserve_at(preferred_base, size, alignment)
    }

    fn reserve_watched(&self, size: usize, alignment: usize) -> nyxia_os::OsResult<VirtualRegion> {
        self.inner.reserve_watched(size, alignment)
    }

    fn commit(
        &self,
        region: &VirtualRegion,
        offset: usize,
        size: usize,
        prot: MemoryProtection,
    ) -> nyxia_os::OsResult<()> {
        self.inner.commit(region, offset, size, prot)
    }

    fn decommit(
        &self,
        region: &VirtualRegion,
        offset: usize,
        size: usize,
    ) -> nyxia_os::OsResult<()> {
        self.decommit_calls.fetch_add(1, Ordering::SeqCst);
        self.inner.decommit(region, offset, size)
    }

    fn protect(
        &self,
        region: &VirtualRegion,
        offset: usize,
        size: usize,
        prot: MemoryProtection,
    ) -> nyxia_os::OsResult<()> {
        self.inner.protect(region, offset, size, prot)
    }

    fn free(&self, region: VirtualRegion) -> nyxia_os::OsResult<()> {
        self.inner.free(region)
    }
}

#[test]
fn guest_allocation_has_committed_in_range_tracks_runs() {
    let mut alloc = GuestAllocation::placeholder(
        VirtualRegion::from_raw(0x1000_0000, 16 * 4096, false),
        0x1000_0000,
        4096,
        0,
    );
    assert!(!alloc.has_committed_in_range(0..0));
    assert!(!alloc.has_committed_in_range(0..16));

    alloc.set_range_state(
        4..6,
        PageState {
            committed: true,
            protection: PAGE_READWRITE,
        },
    );
    assert!(!alloc.has_committed_in_range(0..4));
    assert!(alloc.has_committed_in_range(3..5));
    assert!(alloc.has_committed_in_range(4..5));
    assert!(alloc.has_committed_in_range(5..6));
    assert!(alloc.has_committed_in_range(5..10));
    assert!(!alloc.has_committed_in_range(6..16));

    alloc.set_range_state(4..6, PageState::UNCOMMITTED);
    assert!(!alloc.has_committed_in_range(0..16));
}

#[test]
fn virtual_free_decommit_skips_uncommitted_and_preserves_guards() {
    let dir = std::env::temp_dir().join(format!(
        "nyxia-decommit-fastpath-test-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let vfs = Arc::new(LooseDirVfs::open(&dir).unwrap());
    let mem = Arc::new(CountingHostMemory::new(default_memory()));
    let page = mem.page_size();
    let kernel = KernelContext::new(
        vfs,
        Arc::clone(&mem) as Arc<dyn HostMemory>,
        default_clock().into(),
    );

    // Unreserved range fails without issuing host decommit.
    assert!(!kernel.virtual_free(0x1000_0000, page, MEM_DECOMMIT));
    assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);
    assert_eq!(mem.decommit_calls(), 0);

    let base = kernel.virtual_alloc(0, 4 * page, MEM_RESERVE, PAGE_NOACCESS);
    assert_ne!(base, 0);

    // Reserved-but-uncommitted range succeeds without issuing host decommit.
    assert!(kernel.virtual_free(base, 4 * page, MEM_DECOMMIT));
    assert_eq!(get_last_error(), ERROR_SUCCESS);
    assert_eq!(mem.decommit_calls(), 0);
    assert!(kernel.virtual_free(base + page, page, MEM_DECOMMIT));
    assert_eq!(get_last_error(), ERROR_SUCCESS);
    assert_eq!(mem.decommit_calls(), 0);

    // Pinned-but-uncommitted range (injected pin entry) still fails before the fast path.
    {
        let mut guard = kernel
            .virtual_memory
            .write()
            .unwrap_or_else(|e| e.into_inner());
        guard.pinned_ranges.push(PinnedRange {
            id: u64::MAX,
            start: base,
            end: base + page,
            writable: false,
            import: false,
        });
    }
    assert!(!kernel.virtual_free(base, page, MEM_DECOMMIT));
    assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);
    assert_eq!(mem.decommit_calls(), 0);
    {
        let mut guard = kernel
            .virtual_memory
            .write()
            .unwrap_or_else(|e| e.into_inner());
        guard.pinned_ranges.retain(|pin| pin.id != u64::MAX);
    }

    // Committed range still invokes host decommit and zeroes pages upon recommit.
    let p = base + page;
    assert_eq!(kernel.virtual_alloc(p, page, MEM_COMMIT, PAGE_READWRITE), p);
    unsafe {
        std::ptr::write_bytes(p as *mut u8, 0xAB, page);
    }
    assert!(kernel.virtual_free(p, page, MEM_DECOMMIT));
    assert_eq!(get_last_error(), ERROR_SUCCESS);
    assert_eq!(mem.decommit_calls(), 1);

    // Second decommit on the now-uncommitted page skips host decommit.
    assert!(kernel.virtual_free(p, page, MEM_DECOMMIT));
    assert_eq!(get_last_error(), ERROR_SUCCESS);
    assert_eq!(mem.decommit_calls(), 1);

    // Recommit returns zeroed memory.
    assert_eq!(kernel.virtual_alloc(p, page, MEM_COMMIT, PAGE_READWRITE), p);
    unsafe {
        let slice = std::slice::from_raw_parts(p as *const u8, page);
        assert!(
            slice.iter().all(|&b| b == 0),
            "recommitted page must be zeroed"
        );
    }

    // Range partially overlapping a committed page still issues host decommit.
    assert!(kernel.virtual_free(base, 4 * page, MEM_DECOMMIT));
    assert_eq!(get_last_error(), ERROR_SUCCESS);
    assert_eq!(mem.decommit_calls(), 2);

    assert!(kernel.virtual_free(base, 0, MEM_RELEASE));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn virtual_memory_rwlock_allows_concurrent_reads_and_safe_mutations() {
    let dir = std::env::temp_dir().join(format!("nyxia-hle-vm-rwlock-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    let vfs = Arc::new(LooseDirVfs::open(&dir).expect("open vfs"));
    let mem: Arc<dyn HostMemory> = default_memory().into();
    let page = mem.page_size();
    let kernel = KernelContext::new(vfs, mem, default_clock().into());

    let base = kernel.virtual_alloc(0, 4 * page, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    assert_ne!(base, 0);

    // Two threads must be able to hold `.read()` simultaneously (would time out under Mutex).
    let barrier = nyxia_os::test_wait::BoundedBarrier::new(2);
    std::thread::scope(|s| {
        let _abort = barrier.abort_guard();
        let k1 = Arc::clone(&kernel);
        let b1 = Arc::clone(&barrier);
        let h1 = s.spawn(move || {
            let g = k1.virtual_memory.read().unwrap_or_else(|e| e.into_inner());
            b1.wait("concurrent virtual_memory readers (reader 1)");
            g.find_containing(base, 1).is_some()
        });
        let k2 = Arc::clone(&kernel);
        let b2 = Arc::clone(&barrier);
        let h2 = s.spawn(move || {
            let g = k2.virtual_memory.read().unwrap_or_else(|e| e.into_inner());
            b2.wait("concurrent virtual_memory readers (reader 2)");
            g.allocations.len()
        });
        assert!(h1.join().unwrap());
        assert_eq!(h2.join().unwrap(), 1);
    });

    // Concurrent readers querying while a mutator pins/protects/allocates/frees.
    let done = nyxia_os::test_wait::BoundedGate::new();
    std::thread::scope(|s| {
        let _stop_readers = done.release_guard();
        let mut readers = Vec::new();
        for _ in 0..4 {
            let k = Arc::clone(&kernel);
            let stop = Arc::clone(&done);
            readers.push(s.spawn(move || {
                let mut seen = 0usize;
                while !stop.is_released() {
                    let info = k
                        .query_virtual_allocation(base)
                        .expect("live allocation must stay mapped");
                    assert_eq!(info.allocation_base, base);
                    assert!(info.committed);
                    let (_, alloc_base, _, committed, _) = k
                        .query_virtual_region(base)
                        .expect("live region must stay mapped");
                    assert_eq!(alloc_base, base);
                    assert!(committed);
                    assert!(k.allocation_count() >= 1);
                    seen += 1;
                    std::thread::yield_now();
                }
                seen
            }));
        }

        for iter in 0..32usize {
            let extra = kernel.virtual_alloc(0, page, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
            assert_ne!(extra, 0);
            let pin = kernel
                .pin_virtual_range(extra, page)
                .expect("pin committed page");
            assert!(kernel.virtual_protect(extra, page, PAGE_NOACCESS).is_err());
            drop(pin);
            let target_prot = if iter % 2 == 0 {
                PAGE_READONLY
            } else {
                PAGE_READWRITE
            };
            assert!(kernel.virtual_protect(extra, page, target_prot).is_ok());
            assert!(kernel.virtual_free(extra, 0, MEM_RELEASE));
        }
        done.release();

        for r in readers {
            let _ = r.join().unwrap();
        }
    });

    assert!(kernel.virtual_free(base, 0, MEM_RELEASE));
    let _ = std::fs::remove_dir_all(&dir);
}
