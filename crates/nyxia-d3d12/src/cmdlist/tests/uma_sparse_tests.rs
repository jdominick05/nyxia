//! Unit tests for targeted `MEM_PHYSICAL` UMA auto-import windows, `allocation_base` coalescing
//! boundaries, `BufferAddressRegistry::remove_by_id`, and `UmaAutoImporter::evict_overlapping_slabs`.

use super::*;
use crate::device::SparseRemappedReservations;
use crate::exports::{GuestMemoryPin, GuestMemoryPinner, GuestVirtualAllocation};
use crate::resource::{ActiveHostImportRegistry, UploadTracker};

struct CountingPin(Arc<AtomicUsize>);
impl Drop for CountingPin {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}
impl GuestMemoryPin for CountingPin {}

struct CountingPinner {
    allow: Arc<AtomicBool>,
    acquires: Arc<AtomicUsize>,
    live: Arc<AtomicUsize>,
}

impl GuestMemoryPinner for CountingPinner {
    fn pin_readable(&self, _addr: usize, _size: usize) -> Option<Box<dyn GuestMemoryPin>> {
        if !self.allow.load(Ordering::Acquire) {
            return None;
        }
        self.acquires.fetch_add(1, Ordering::AcqRel);
        self.live.fetch_add(1, Ordering::AcqRel);
        Some(Box::new(CountingPin(Arc::clone(&self.live))))
    }
}

#[test]
fn contiguous_committed_readable_span_stops_at_physical_allocation_base_boundaries() {
    const PAGE: usize = 64 * 1024;
    const PAGE_READWRITE: u32 = 0x04;

    // Layout (4 contiguous 64 KiB runs):
    // [0..1*PAGE): non-physical reservation R0
    // [1..2*PAGE): MEM_PHYSICAL reservation A (run 0, allocation_base = base + 1*PAGE)
    // [2..3*PAGE): MEM_PHYSICAL reservation A (run 1, allocation_base = base + 1*PAGE)
    // [3..4*PAGE): MEM_PHYSICAL reservation B (run 0, allocation_base = base + 3*PAGE)
    let base: usize = 0x2000_0000;
    let phys_a = base + PAGE;
    let phys_a_run1 = base + 2 * PAGE;
    let phys_b = base + 3 * PAGE;
    let query: crate::exports::VirtualAllocationQueryCallback = Arc::new(move |addr: usize| {
        if (base..phys_a).contains(&addr) {
            Some(GuestVirtualAllocation {
                allocation_base: base,
                allocation_size: PAGE,
                region_base: base,
                region_size: PAGE,
                committed: true,
                protection: PAGE_READWRITE,
                is_physical: false,
            })
        } else if (phys_a..phys_a_run1).contains(&addr) {
            Some(GuestVirtualAllocation {
                allocation_base: phys_a,
                allocation_size: 2 * PAGE,
                region_base: phys_a,
                region_size: PAGE,
                committed: true,
                protection: PAGE_READWRITE,
                is_physical: true,
            })
        } else if (phys_a_run1..phys_b).contains(&addr) {
            Some(GuestVirtualAllocation {
                allocation_base: phys_a,
                allocation_size: 2 * PAGE,
                region_base: phys_a_run1,
                region_size: PAGE,
                committed: true,
                protection: PAGE_READWRITE,
                is_physical: true,
            })
        } else if (phys_b..phys_b + PAGE).contains(&addr) {
            Some(GuestVirtualAllocation {
                allocation_base: phys_b,
                allocation_size: PAGE,
                region_base: phys_b,
                region_size: PAGE,
                committed: true,
                protection: PAGE_READWRITE,
                is_physical: true,
            })
        } else {
            None
        }
    });

    // Starting inside MEM_PHYSICAL A coalesces A's two runs, stops at non-physical R0 backward
    // and at MEM_PHYSICAL B (`allocation_base != phys_a`) forward.
    assert_eq!(
        contiguous_committed_readable_span(&query, (phys_a + 64) as u64, 128, (8 * PAGE) as u64),
        Ok((phys_a as u64, (2 * PAGE) as u64))
    );
    assert_eq!(
        contiguous_committed_readable_span(
            &query,
            (phys_a_run1 + 64) as u64,
            128,
            (8 * PAGE) as u64
        ),
        Ok((phys_a as u64, (2 * PAGE) as u64))
    );

    // Starting inside MEM_PHYSICAL B stops at MEM_PHYSICAL A backward.
    assert_eq!(
        contiguous_committed_readable_span(&query, (phys_b + 64) as u64, 128, (8 * PAGE) as u64),
        Ok((phys_b as u64, PAGE as u64))
    );

    // Starting inside non-physical R0 stops at MEM_PHYSICAL A forward.
    assert_eq!(
        contiguous_committed_readable_span(&query, (base + 64) as u64, 128, (8 * PAGE) as u64),
        Ok((base as u64, PAGE as u64))
    );
}

#[test]
fn buffer_address_registry_remove_by_id_removes_only_matching_entries() {
    let host = gantry_host_api::mock::MockHost::new();
    let desc = BufferDesc::new(4096, BufferUsage::VERTEX).in_memory(MemoryClass::Upload);
    let b1 = host.create_buffer(&desc).unwrap();
    let b2 = host.create_buffer(&desc).unwrap();
    let b3 = host.create_buffer(&desc).unwrap();

    let reg = BufferAddressRegistry::default();
    reg.insert(0x1000_0000, 4096, b1);
    reg.insert(0x1000_1000, 4096, b2);
    reg.insert(0x1000_0000, 8192, b2);
    reg.insert(0x2000_0000, 4096, b3);

    // Before removal, LIFO resolves 0x1000_0000 to `b2`.
    assert_eq!(reg.resolve(0x1000_0000), Some((b2, 0, 8192)));
    assert_eq!(reg.resolve(0x1000_1040), Some((b2, 0x1040, 8192 - 0x1040)));
    assert_eq!(reg.resolve(0x2000_0080), Some((b3, 0x80, 4096 - 0x80)));

    // Remove `b2`: both `b2` entries disappear, exposing underlying `b1` while preserving `b3`.
    reg.remove_by_id(b2);
    assert_eq!(reg.resolve(0x1000_0000), Some((b1, 0, 4096)));
    assert_eq!(reg.resolve_covering(0x1000_0000, 8192), None);
    assert_eq!(reg.resolve(0x1000_1040), None);
    assert_eq!(reg.resolve(0x2000_0080), Some((b3, 0x80, 4096 - 0x80)));

    // Removing a non-present id is a harmless no-op.
    reg.remove_by_id(b2);
    assert_eq!(reg.resolve(0x1000_0000), Some((b1, 0, 4096)));
}

#[test]
fn uma_auto_importer_static_physical_tight_window_eviction_and_sparse_transition() {
    const ALIGN: usize = 64 * 1024;
    const PAGE_READWRITE: u32 = 0x04;
    // Layout:
    // [reg_va .. reg_va + ALIGN): non-physical
    // [phys_va .. phys_va + 4*ALIGN): single static MEM_PHYSICAL reservation (4 pages)
    let mut backing = vec![0u8; 6 * ALIGN];
    let reg_va = (backing.as_ptr() as usize + (ALIGN - 1)) & !(ALIGN - 1);
    let reg_off = reg_va - backing.as_ptr() as usize;
    let phys_va = reg_va + ALIGN;
    let phys_off = reg_off + ALIGN;
    backing[phys_off + 64..phys_off + 72].copy_from_slice(&[0x11; 8]);
    backing[phys_off + 2 * ALIGN + 64..phys_off + 2 * ALIGN + 72].copy_from_slice(&[0x22; 8]);

    let query: crate::exports::VirtualAllocationQueryCallback = Arc::new(move |addr: usize| {
        if (reg_va..phys_va).contains(&addr) {
            Some(GuestVirtualAllocation {
                allocation_base: reg_va,
                allocation_size: ALIGN,
                region_base: reg_va,
                region_size: ALIGN,
                committed: true,
                protection: PAGE_READWRITE,
                is_physical: false,
            })
        } else if (phys_va..phys_va + 4 * ALIGN).contains(&addr) {
            Some(GuestVirtualAllocation {
                allocation_base: phys_va,
                allocation_size: 4 * ALIGN,
                region_base: phys_va,
                region_size: 4 * ALIGN,
                committed: true,
                protection: PAGE_READWRITE,
                is_physical: true,
            })
        } else {
            None
        }
    });

    let host = Arc::new(ReplayTestHost::new());
    *host.import_align.lock().unwrap() = Some(ALIGN as u64);
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let active_imports = Arc::new(ActiveHostImportRegistry::default());
    let tracker = Arc::new(UploadTracker::default());
    let sparse: SparseRemappedReservations = Arc::new(RwLock::new(HashSet::new()));
    let acquires = Arc::new(AtomicUsize::new(0));
    let live = Arc::new(AtomicUsize::new(0));
    let pinner: Arc<dyn GuestMemoryPinner> = Arc::new(CountingPinner {
        allow: Arc::new(AtomicBool::new(true)),
        acquires: Arc::clone(&acquires),
        live: Arc::clone(&live),
    });
    let uma = UmaAutoImporter::new(
        host.clone(),
        Arc::clone(&buffer_addrs),
        Some(Arc::clone(&query)),
        Some(pinner),
        true,
    )
    .with_active_host_imports(Arc::clone(&active_imports))
    .with_upload_tracker(Arc::clone(&tracker))
    .with_sparse_reservations(Arc::clone(&sparse))
    .with_max_window_for_test((4 * ALIGN) as u64);

    // 1. Static MEM_PHYSICAL imports ONLY the tight aligned [phys_va .. phys_va + ALIGN) window
    //    (NOT the full 4*ALIGN reservation!).
    let (p0_buf, p0_off, p0_rem) = uma
        .resolve_or_auto_import_buffer((phys_va + 64) as u64, 128)
        .expect("static MEM_PHYSICAL tight import succeeds");
    assert_eq!(p0_off, 64);
    assert_eq!(p0_rem, (ALIGN - 64) as u64);
    assert_eq!(
        host.imported_ptrs.lock().unwrap().as_slice(),
        &[(phys_va, ALIGN as u64)]
    );
    assert_eq!(live.load(Ordering::Acquire), 1);

    // 2. `resolve_or_import_slab` NEVER returns or aliases a MEM_PHYSICAL slab.
    assert_eq!(uma.resolve_or_import_slab((phys_va + 64) as u64, 128), None);
    assert_eq!(
        uma.resolve_or_import_slab((phys_va + ALIGN + 64) as u64, 128),
        None
    );

    // 3. Import page 2 in the same static MEM_PHYSICAL reservation -> separate tight 64 KiB slab.
    let (p2_buf, p2_off, p2_rem) = uma
        .resolve_or_auto_import_buffer((phys_va + 2 * ALIGN + 64) as u64, 128)
        .expect("page 2 tight import succeeds");
    assert_ne!(p2_buf, p0_buf);
    assert_eq!(p2_off, 64);
    assert_eq!(p2_rem, (ALIGN - 64) as u64);
    assert_eq!(live.load(Ordering::Acquire), 2);

    // 4. Non-physical slab created via `resolve_or_import_slab` is aliasable and NEVER evicted.
    let (reg_buf, reg_slab_off) = uma
        .resolve_or_import_slab((reg_va + 128) as u64, 256)
        .expect("non-physical slab aliases cleanly");
    assert_eq!(reg_slab_off, 128);
    assert_eq!(live.load(Ordering::Acquire), 3);

    // Evicting non-physical range or untouched page 1 evicts 0 slabs and skips `wait_idle`.
    assert_eq!(
        uma.evict_overlapping_slabs(&[
            (reg_va as u64, (reg_va + ALIGN) as u64),
            ((phys_va + ALIGN) as u64, (phys_va + 2 * ALIGN) as u64),
        ]),
        0
    );
    assert_eq!(host.wait_idle_calls.load(Ordering::Relaxed), 0);
    assert_eq!(live.load(Ordering::Acquire), 3);
    assert_eq!(
        buffer_addrs.resolve(reg_va as u64).map(|x| x.0),
        Some(reg_buf)
    );

    // 5. Evicting page 0 removes ONLY page 0's slab, removes its BufferId from
    //    `BufferAddressRegistry`, calls `wait_idle()` once, destroys its buffer, and drops its
    //    pin + ActiveHostImportRegistry reservation!
    assert_eq!(
        uma.evict_overlapping_slabs(&[(phys_va as u64, (phys_va + ALIGN) as u64)]),
        1
    );
    assert_eq!(host.wait_idle_calls.load(Ordering::Relaxed), 1);
    assert_eq!(host.destroyed_buffers.load(Ordering::Relaxed), 1);
    assert_eq!(live.load(Ordering::Acquire), 2);
    assert_eq!(buffer_addrs.resolve((phys_va + 64) as u64), None);
    // Page 2 and non-physical slab remain intact.
    assert_eq!(
        buffer_addrs
            .resolve((phys_va + 2 * ALIGN + 64) as u64)
            .map(|x| x.0),
        Some(p2_buf)
    );
    assert_eq!(
        buffer_addrs.resolve(reg_va as u64).map(|x| x.0),
        Some(reg_buf)
    );
    // ActiveHostImportRegistry reservation for page 0 was released.
    let re_guard = active_imports
        .try_reserve(phys_va, ALIGN)
        .expect("evicted page 0 range guard must be released");
    drop(re_guard);

    // 6. Marking `phys_va` sparse causes re-import of page 0 to use transient-pinned GuestVaSync
    //    with zero new `import_host_buffer` calls and zero additional permanent pins.
    sparse.write().unwrap().insert(phys_va);
    let imports_before = host.import_attempts.load(Ordering::Relaxed);
    let (fb_buf, fb_off, fb_rem) = uma
        .resolve_or_auto_import_buffer((phys_va + 64) as u64, 128)
        .expect("sparse MEM_PHYSICAL falls back to GuestVaSync");
    assert_ne!(fb_buf, p0_buf);
    assert_eq!(fb_off, 64);
    assert!(fb_rem >= 128);
    assert_eq!(host.import_attempts.load(Ordering::Relaxed), imports_before);
    // Still only 2 live permanent pins (page 2 + non-physical); fallback holds 0 permanent pins.
    assert_eq!(live.load(Ordering::Acquire), 2);

    // Mutate guest RAM and flush -> transient pin acquires & drops immediately, bytes sync.
    backing[phys_off + 64..phys_off + 72].copy_from_slice(&[0x77; 8]);
    tracker.flush_all_mapped().unwrap();
    assert_eq!(live.load(Ordering::Acquire), 2);
    let mut readback = vec![0u8; 8];
    let mut mapped = host.map_buffer(fb_buf, 64, 8).unwrap();
    mapped.read(0, &mut readback).unwrap();
    host.unmap_buffer(mapped);
    assert_eq!(readback, [0x77; 8]);

    drop(uma);
    assert_eq!(live.load(Ordering::Acquire), 0);
}

#[test]
fn uma_auto_importer_evict_overlapping_slabs_wait_idle_failure_fails_closed() {
    const ALIGN: usize = 64 * 1024;
    const PAGE_READWRITE: u32 = 0x04;

    let backing = vec![0x5Au8; 2 * ALIGN];
    let phys_va = (backing.as_ptr() as usize + (ALIGN - 1)) & !(ALIGN - 1);
    let query: crate::exports::VirtualAllocationQueryCallback = Arc::new(move |addr: usize| {
        if (phys_va..phys_va + ALIGN).contains(&addr) {
            Some(GuestVirtualAllocation {
                allocation_base: phys_va,
                allocation_size: ALIGN,
                region_base: phys_va,
                region_size: ALIGN,
                committed: true,
                protection: PAGE_READWRITE,
                is_physical: true,
            })
        } else {
            None
        }
    });

    let host = Arc::new(ReplayTestHost::new());
    *host.import_align.lock().unwrap() = Some(ALIGN as u64);
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let active_imports = Arc::new(ActiveHostImportRegistry::default());
    let live = Arc::new(AtomicUsize::new(0));
    let uma = UmaAutoImporter::new(
        host.clone(),
        Arc::clone(&buffer_addrs),
        Some(query),
        Some(Arc::new(CountingPinner {
            allow: Arc::new(AtomicBool::new(true)),
            acquires: Arc::new(AtomicUsize::new(0)),
            live: Arc::clone(&live),
        })),
        true,
    )
    .with_active_host_imports(Arc::clone(&active_imports));

    let (_buf, _, _) = uma
        .resolve_or_auto_import_buffer((phys_va + 64) as u64, 128)
        .expect("static MEM_PHYSICAL import succeeds");
    assert_eq!(live.load(Ordering::Acquire), 1);
    assert!(buffer_addrs.resolve((phys_va + 64) as u64).is_some());

    // Simulate GPU wait_idle failure during eviction: must fail closed by skipping
    // `destroy_buffer` and leaking both the pin and the ActiveHostImportRegistry guard.
    host.fail_wait_idle.store(true, Ordering::Release);
    assert_eq!(
        uma.evict_overlapping_slabs(&[(phys_va as u64, (phys_va + ALIGN) as u64)]),
        1
    );
    assert_eq!(host.wait_idle_calls.load(Ordering::Relaxed), 1);
    assert_eq!(host.destroyed_buffers.load(Ordering::Relaxed), 0);
    assert_eq!(buffer_addrs.resolve((phys_va + 64) as u64), None);
    // Pin and range guard remain leaked (live == 1 and range stays reserved).
    assert_eq!(live.load(Ordering::Acquire), 1);
    assert!(active_imports.try_reserve(phys_va, ALIGN).is_none());

    drop(uma);
    assert_eq!(live.load(Ordering::Acquire), 1);
}

#[test]
fn uma_auto_importer_evict_overlapping_placed_imports_coalesces_wait_idle_and_fails_closed() {
    use crate::resource::{EvictableExternalHostImport, ExternalHostImportBacking};
    use std::sync::Mutex;

    const ALIGN: usize = 64 * 1024;
    const PAGE_READWRITE: u32 = 0x04;

    let backing = vec![0x3Cu8; 4 * ALIGN];
    let phys_va = (backing.as_ptr() as usize + (ALIGN - 1)) & !(ALIGN - 1);
    let page0 = phys_va;
    let page1 = phys_va + ALIGN;
    let page2 = phys_va + 2 * ALIGN;
    let query: crate::exports::VirtualAllocationQueryCallback = Arc::new(move |addr: usize| {
        if (phys_va..phys_va + 3 * ALIGN).contains(&addr) {
            Some(GuestVirtualAllocation {
                allocation_base: phys_va,
                allocation_size: 3 * ALIGN,
                region_base: phys_va,
                region_size: 3 * ALIGN,
                committed: true,
                protection: PAGE_READWRITE,
                is_physical: true,
            })
        } else {
            None
        }
    });

    let host = Arc::new(ReplayTestHost::new());
    *host.import_align.lock().unwrap() = Some(ALIGN as u64);
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let active_imports = Arc::new(ActiveHostImportRegistry::default());
    let live = Arc::new(AtomicUsize::new(0));
    let pinner: Arc<dyn GuestMemoryPinner> = Arc::new(CountingPinner {
        allow: Arc::new(AtomicBool::new(true)),
        acquires: Arc::new(AtomicUsize::new(0)),
        live: Arc::clone(&live),
    });
    let uma = UmaAutoImporter::new(
        host.clone(),
        Arc::clone(&buffer_addrs),
        Some(query),
        Some(Arc::clone(&pinner)),
        true,
    )
    .with_active_host_imports(Arc::clone(&active_imports));

    // 1. Create a UMA slab on page 0 and an evictable placed external host import on page 1.
    let (_slab_buf, _, _) = uma
        .resolve_or_auto_import_buffer((page0 + 64) as u64, 128)
        .expect("page 0 UMA import succeeds");
    let placed_guard = active_imports
        .try_reserve(page1, ALIGN)
        .expect("page 1 range guard");
    let placed_pin = pinner.pin_readable(page1, ALIGN).expect("page 1 pin");
    let placed_desc =
        BufferDesc::new(ALIGN as u64, BufferUsage::VERTEX).in_memory(MemoryClass::Upload);
    let placed_buf = unsafe { host.import_host_buffer(&placed_desc, page1) }.unwrap();
    buffer_addrs.insert(page1 as u64, ALIGN as u64, placed_buf);
    let placed_slot: EvictableExternalHostImport =
        Arc::new(Mutex::new(Some(ExternalHostImportBacking {
            base: page1 as u64,
            size: ALIGN as u64,
            buf_id: placed_buf,
            pin: placed_pin,
            range_guard: placed_guard,
        })));
    uma.register_evictable_placed_import(Arc::downgrade(&placed_slot));
    assert_eq!(live.load(Ordering::Acquire), 2);

    // Non-overlapping range evicts nothing and skips wait_idle.
    assert_eq!(
        uma.evict_overlapping_slabs(&[(page2 as u64, (page2 + ALIGN) as u64)]),
        0
    );
    assert_eq!(host.wait_idle_calls.load(Ordering::Relaxed), 0);
    assert!(placed_slot.lock().unwrap().is_some());

    // Evicting pages 0..2 coalesces both the UMA slab and the placed import into ONE wait_idle().
    assert_eq!(
        uma.evict_overlapping_slabs(&[(page0 as u64, (page1 + ALIGN) as u64)]),
        2
    );
    assert_eq!(host.wait_idle_calls.load(Ordering::Relaxed), 1);
    assert_eq!(host.destroyed_buffers.load(Ordering::Relaxed), 2);
    assert_eq!(live.load(Ordering::Acquire), 0);
    assert_eq!(buffer_addrs.resolve((page0 + 64) as u64), None);
    assert_eq!(buffer_addrs.resolve((page1 + 64) as u64), None);
    assert!(placed_slot.lock().unwrap().is_none());
    drop(
        active_imports
            .try_reserve(page1, ALIGN)
            .expect("evicted placed range guard released"),
    );

    // 2. Evicting a placed import when wait_idle() fails MUST fail closed: skip destroy_buffer,
    //    leak pin + range_guard, clear BufferAddressRegistry, and empty the slot so later drop
    //    will not double-destroy.
    let fail_guard = active_imports
        .try_reserve(page2, ALIGN)
        .expect("page 2 range guard");
    let fail_pin = pinner.pin_readable(page2, ALIGN).expect("page 2 pin");
    let fail_buf = unsafe { host.import_host_buffer(&placed_desc, page2) }.unwrap();
    buffer_addrs.insert(page2 as u64, ALIGN as u64, fail_buf);
    let fail_slot: EvictableExternalHostImport =
        Arc::new(Mutex::new(Some(ExternalHostImportBacking {
            base: page2 as u64,
            size: ALIGN as u64,
            buf_id: fail_buf,
            pin: fail_pin,
            range_guard: fail_guard,
        })));
    uma.register_evictable_placed_import(Arc::downgrade(&fail_slot));
    assert_eq!(live.load(Ordering::Acquire), 1);

    host.fail_wait_idle.store(true, Ordering::Release);
    assert_eq!(
        uma.evict_overlapping_slabs(&[(page2 as u64, (page2 + ALIGN) as u64)]),
        1
    );
    assert_eq!(host.wait_idle_calls.load(Ordering::Relaxed), 2);
    assert_eq!(host.destroyed_buffers.load(Ordering::Relaxed), 2);
    assert_eq!(buffer_addrs.resolve((page2 + 64) as u64), None);
    assert!(fail_slot.lock().unwrap().is_none());
    // Pin + range guard stayed leaked on wait_idle failure.
    assert_eq!(live.load(Ordering::Acquire), 1);
    assert!(active_imports.try_reserve(page2, ALIGN).is_none());

    drop(uma);
    assert_eq!(live.load(Ordering::Acquire), 1);
}
