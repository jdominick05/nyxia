//! Tests for the DirectStorage guest-write completion notification hook.

use std::io::Write;
use std::sync::{Arc, Mutex};

use super::*;
use crate::dstorage::notify::{
    clear_dstorage_guest_write_notifier_if_generation, set_dstorage_guest_write_notifier,
};

/// Serializes tests that install the process-wide guest-write notifier.
static NOTIFY_LOCK: Mutex<()> = Mutex::new(());

struct ScopedNotifier {
    _lock: std::sync::MutexGuard<'static, ()>,
    generation: u64,
    events: Arc<Mutex<Vec<(u64, usize)>>>,
}

impl ScopedNotifier {
    fn install() -> Self {
        let lock = NOTIFY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let events = Arc::new(Mutex::new(Vec::new()));
        let recorded = Arc::clone(&events);
        let generation = set_dstorage_guest_write_notifier(Some(Arc::new(move |va, len| {
            recorded
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push((va, len));
        })));
        Self {
            _lock: lock,
            generation,
            events,
        }
    }

    fn events_for(&self, va: u64) -> Vec<(u64, usize)> {
        self.events
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .copied()
            .filter(|&(addr, _)| addr == va)
            .collect()
    }

    fn events_in(&self, start: u64, len: usize) -> Vec<(u64, usize)> {
        let end = start + len as u64;
        self.events
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .copied()
            .filter(|&(addr, sz)| addr < end && addr + sz as u64 > start)
            .collect()
    }
}

impl Drop for ScopedNotifier {
    fn drop(&mut self) {
        clear_dstorage_guest_write_notifier_if_generation(self.generation);
    }
}

fn zlib_compress(plain: &[u8]) -> Vec<u8> {
    let mut enc = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
    enc.write_all(plain).unwrap();
    enc.finish().unwrap()
}

#[test]
fn windows_memory_copy_and_file_read_notify_destination() {
    let hook = ScopedNotifier::install();
    let src = [0x42u8; 64];
    let mut dst = [0u8; 64];
    let req = DStorageRequest {
        options: DStorageRequestOptions::new(
            DSTORAGE_REQUEST_SOURCE_MEMORY,
            DSTORAGE_REQUEST_DESTINATION_MEMORY,
            0,
        ),
        source: DStorageSource {
            memory: DStorageSourceMemory {
                source: src.as_ptr().cast::<c_void>(),
                size: src.len() as u32,
            },
        },
        destination: DStorageDestination {
            memory: DStorageDestinationMemory {
                buffer: dst.as_mut_ptr().cast::<c_void>(),
                size: dst.len() as u32,
            },
        },
        uncompressed_size: src.len() as u32,
        cancellation_tag: 0,
        name: std::ptr::null(),
    };
    let hr = super::super::execute::execute_request(&req);
    assert_eq!(hr, S_OK);
    assert_eq!(dst, src);
    assert_eq!(
        hook.events_for(dst.as_ptr() as u64),
        vec![(dst.as_ptr() as u64, 64)]
    );

    // Also verify uncompressed file-to-memory path using a real temporary `LooseDirVfs`.
    let temp_dir =
        std::env::temp_dir().join(format!("nyxia-dstorage-notify-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&temp_dir);
    std::fs::create_dir_all(&temp_dir).unwrap();
    std::fs::write(temp_dir.join("data.bin"), vec![0xABu8; 48]).unwrap();
    let vfs: Arc<dyn TitleVfs> = Arc::new(nyxia_vfs::LooseDirVfs::open(&temp_dir).unwrap());
    let handle = vfs.open("data.bin").unwrap();
    let file_obj = Box::new(DStorageFileObject {
        lp_vtbl: dstorage_file_vtbl(),
        refcount: AtomicU32::new(1),
        vfs,
        handle,
        file_size: 48,
        closed: AtomicBool::new(false),
    });
    let file_ptr = Box::into_raw(file_obj);
    let mut file_dst = [0u8; 48];
    let file_req = DStorageRequest {
        options: DStorageRequestOptions::new(
            DSTORAGE_REQUEST_SOURCE_FILE,
            DSTORAGE_REQUEST_DESTINATION_MEMORY,
            0,
        ),
        source: DStorageSource {
            file: DStorageSourceFile {
                source: file_ptr.cast::<c_void>(),
                offset: 0,
                size: 48,
            },
        },
        destination: DStorageDestination {
            memory: DStorageDestinationMemory {
                buffer: file_dst.as_mut_ptr().cast::<c_void>(),
                size: 48,
            },
        },
        uncompressed_size: 48,
        cancellation_tag: 0,
        name: std::ptr::null(),
    };
    let hr = super::super::execute::execute_request(&file_req);
    assert_eq!(hr, S_OK);
    assert!(file_dst.iter().all(|&b| b == 0xAB));
    assert_eq!(
        hook.events_for(file_dst.as_ptr() as u64),
        vec![(file_dst.as_ptr() as u64, 48)]
    );
    // SAFETY: created via `Box::into_raw` above.
    unsafe { drop(Box::from_raw(file_ptr)) };
    let _ = std::fs::remove_dir_all(&temp_dir);
}

#[test]
fn xbox_memory_copy_and_zlib_notify_and_failures_do_not() {
    let hook = ScopedNotifier::install();
    let mut scratch = DStorageScratch::default();

    // Uncompressed Xbox memory copy.
    let src = [0x77u8; 128];
    let mut dst = [0u8; 128];
    let mut req = dummy_mem_req(
        DStorageRequestOptionsXbox::new(1, false, 0, 0, false, false),
        dst.as_mut_ptr().cast::<c_void>(),
        dst.len() as u32,
        src.as_ptr().cast::<c_void>(),
        src.len() as u32,
    );
    assert_eq!(
        execute_request_xbox(&mut req, &mut scratch),
        DStorageRequestResult::OK
    );
    assert_eq!(dst, src);
    assert_eq!(
        hook.events_for(dst.as_ptr() as u64),
        vec![(dst.as_ptr() as u64, 128)]
    );

    // Xbox zlib decompress (virtual destination).
    let plain: Vec<u8> = (0..512).map(|i| (i * 3) as u8).collect();
    let compressed = zlib_compress(&plain);
    let mut z_dst = vec![0u8; plain.len()];
    let mut z_req = dummy_mem_req(
        DStorageRequestOptionsXbox::new(1, true, 0, 0, false, false),
        z_dst.as_mut_ptr().cast::<c_void>(),
        z_dst.len() as u32,
        compressed.as_ptr().cast::<c_void>(),
        compressed.len() as u32,
    );
    assert_eq!(
        execute_request_xbox(&mut z_req, &mut scratch),
        DStorageRequestResult::OK
    );
    assert_eq!(z_dst, plain);
    assert_eq!(
        hook.events_for(z_dst.as_ptr() as u64),
        vec![(z_dst.as_ptr() as u64, plain.len())]
    );

    // Corrupt zlib checksum must NOT notify destination.
    let mut bad = compressed;
    *bad.last_mut().unwrap() ^= 0xFF;
    let mut bad_dst = vec![0u8; plain.len()];
    let mut bad_req = dummy_mem_req(
        DStorageRequestOptionsXbox::new(1, true, 0, 0, false, false),
        bad_dst.as_mut_ptr().cast::<c_void>(),
        bad_dst.len() as u32,
        bad.as_ptr().cast::<c_void>(),
        bad.len() as u32,
    );
    assert_eq!(execute_request_xbox(&mut bad_req, &mut scratch).hr, E_FAIL);
    assert!(hook.events_for(bad_dst.as_ptr() as u64).is_empty());
}

#[test]
fn xbox_bcpack_virtual_destination_notifies_on_success() {
    let hook = ScopedNotifier::install();
    let mut scratch = DStorageScratch::default();

    // Missing tables must fail closed without notifying.
    let empty_tables = Arc::new(BcPackTableSet::default());
    let mut fail_dst = vec![0u8; 64];
    let fail_src = [0u8; 64];
    let mut fail_req = dummy_mem_req(
        DStorageRequestOptionsXbox::new(
            1,
            false,
            u32::from(BcPackMode::Bc1.as_raw()),
            0,
            false,
            false,
        ),
        fail_dst.as_mut_ptr().cast::<c_void>(),
        fail_dst.len() as u32,
        fail_src.as_ptr().cast::<c_void>(),
        fail_src.len() as u32,
    );
    fail_req.bcpack_tables = Some(empty_tables);
    assert_ne!(execute_request_xbox(&mut fail_req, &mut scratch).hr, S_OK);
    assert!(hook.events_for(fail_dst.as_ptr() as u64).is_empty());

    // Valid synthetic BCPack stream notifies `(dst_va, dst_len)` on success.
    let (tables, cases) = super::build_synthetic_bcpack_fixture();
    let tables = Arc::new(tables);
    let case = &cases[0];
    let mut dst = vec![0u8; case.expected.len()];
    let mut req = dummy_mem_req(
        DStorageRequestOptionsXbox::new(1, false, u32::from(case.mode.as_raw()), 0, false, false),
        dst.as_mut_ptr().cast::<c_void>(),
        dst.len() as u32,
        case.src.as_ptr().cast::<c_void>(),
        case.src.len() as u32,
    );
    req.bcpack_tables = Some(tables);
    assert_eq!(
        execute_request_xbox(&mut req, &mut scratch),
        DStorageRequestResult::OK
    );
    assert_eq!(dst, case.expected);
    assert_eq!(
        hook.events_for(dst.as_ptr() as u64),
        vec![(dst.as_ptr() as u64, case.expected.len())]
    );
}

#[test]
fn mapped_physical_page_write_notifies_coalesced_virtual_range() {
    use crate::gamecore::{
        XMEM_PAGE_SIZE_DEFAULT, mapped_ranges_for_physical_write, xmem_apply_mapping_ops_with_pfns,
    };

    let hook = ScopedNotifier::install();
    let base_va = 0x5000_0000usize;
    let pfn_a = 0x9000_0001u64;
    let pfn_b = 0x9000_0002u64;
    let ops = [crate::gamecore::XMemMappingOp::Map {
        start: base_va,
        len: 2 * XMEM_PAGE_SIZE_DEFAULT,
    }];
    xmem_apply_mapping_ops_with_pfns(
        &ops,
        &[(base_va, pfn_a), (base_va + XMEM_PAGE_SIZE_DEFAULT, pfn_b)],
    );

    let ranges =
        mapped_ranges_for_physical_write(&[pfn_a, pfn_b], 0x100, XMEM_PAGE_SIZE_DEFAULT + 0x200);
    assert_eq!(
        ranges,
        vec![(base_va as u64 + 0x100, XMEM_PAGE_SIZE_DEFAULT + 0x200)]
    );

    super::super::notify::notify_physical_write(
        &[pfn_a, pfn_b],
        0x100,
        XMEM_PAGE_SIZE_DEFAULT + 0x200,
    );
    assert_eq!(
        hook.events_in(base_va as u64, 2 * XMEM_PAGE_SIZE_DEFAULT),
        vec![(base_va as u64 + 0x100, XMEM_PAGE_SIZE_DEFAULT + 0x200)]
    );

    // Unmapping clears reverse PFN->VA index cleanly.
    crate::gamecore::xmem_apply_mapping_ops(&[crate::gamecore::XMemMappingOp::Unmap {
        start: base_va,
        end: base_va + 2 * XMEM_PAGE_SIZE_DEFAULT,
    }]);
    assert!(mapped_ranges_for_physical_write(&[pfn_a, pfn_b], 0, 1024).is_empty());
}

#[test]
fn virtual_free_decommit_release_and_failure_manage_pfn_va_mappings() {
    use crate::gamecore::{
        XMEM_PAGE_SIZE_DEFAULT, mapped_ranges_for_physical_write,
        win64_xmem_allocate_physical_pages, win64_xmem_free_physical_pages,
        win64_xmem_map_physical_pages,
    };
    use crate::kernel::abi::win64_virtual_free;
    use crate::kernel::{KernelContext, MEM_DECOMMIT, MEM_PHYSICAL, MEM_RELEASE};

    let temp_dir = std::env::temp_dir().join(format!(
        "nyxia-dstorage-vf-test-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = std::fs::create_dir_all(&temp_dir);
    struct TempDirGuard(std::path::PathBuf);
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let _temp_guard = TempDirGuard(temp_dir.clone());
    let vfs: Arc<dyn TitleVfs> = Arc::new(nyxia_vfs::LooseDirVfs::open(&temp_dir).unwrap());
    let ctx = KernelContext::new(
        vfs,
        Arc::from(nyxia_os::default_memory()),
        Arc::from(nyxia_os::default_clock()),
    );
    let _guard = KernelContext::enter(&ctx);

    let mut wanted = 2u64;
    let mut pfns = [0u64; 2];
    // SAFETY: valid writable pointers for 2 PFNs.
    assert_eq!(
        unsafe { win64_xmem_allocate_physical_pages(0, &mut wanted, pfns.as_mut_ptr()) },
        1
    );
    struct PfnGuard([u64; 2]);
    impl Drop for PfnGuard {
        fn drop(&mut self) {
            // SAFETY: live PFNs allocated above.
            let _ = unsafe { win64_xmem_free_physical_pages(self.0.len(), self.0.as_ptr()) };
        }
    }
    let _pfn_guard = PfnGuard(pfns);

    // 1. Reserve 2 physical 64 KiB pages and map both PFNs.
    let va_decommit =
        ctx.virtual_alloc_physical(0, 2 * XMEM_PAGE_SIZE_DEFAULT, MEM_PHYSICAL as u64);
    assert_ne!(va_decommit, 0);
    // SAFETY: valid mapped placeholder and PFN slice.
    let mapped =
        unsafe { win64_xmem_map_physical_pages(va_decommit as *mut c_void, 2, pfns.as_ptr()) };
    assert_eq!(mapped as usize, va_decommit);
    assert_eq!(
        mapped_ranges_for_physical_write(&[pfns[0]], 0, 256),
        vec![(va_decommit as u64, 256)]
    );

    // 2. Failed `VirtualFree(MEM_RELEASE, size != 0)` must leave the reverse mapping intact.
    assert_eq!(
        win64_virtual_free(va_decommit, XMEM_PAGE_SIZE_DEFAULT, MEM_RELEASE),
        0
    );
    assert_eq!(
        mapped_ranges_for_physical_write(&[pfns[0]], 0, 256),
        vec![(va_decommit as u64, 256)]
    );

    // 3. `VirtualFree(MEM_DECOMMIT)` on page 0 prunes page 0 while preserving page 1.
    assert_eq!(
        win64_virtual_free(va_decommit, XMEM_PAGE_SIZE_DEFAULT, MEM_DECOMMIT),
        1
    );
    assert!(mapped_ranges_for_physical_write(&[pfns[0]], 0, 256).is_empty());
    assert_eq!(
        mapped_ranges_for_physical_write(&[pfns[1]], 0, 256),
        vec![((va_decommit + XMEM_PAGE_SIZE_DEFAULT) as u64, 256)]
    );

    // 4. `VirtualFree(MEM_RELEASE, size = 0)` releases the entire allocation and prunes page 1.
    assert_eq!(win64_virtual_free(va_decommit, 0, MEM_RELEASE), 1);
    assert!(mapped_ranges_for_physical_write(&[pfns[1]], 0, 256).is_empty());
}
