//! Unit tests for zero-copy backing-VA aliasing in `BufferAddressRegistry` and
//! `UmaAutoImporter`, bounded `MEM_PHYSICAL` UMA auto-import slab windows, `allocation_base`
//! coalescing boundaries, `BufferAddressRegistry::remove_by_id`, and
//! `UmaAutoImporter::evict_overlapping_slabs`.

use super::*;
use crate::cmdlist::uma::{
    MAX_PHYSICAL_UMA_IMPORT_WINDOW, compute_uma_auto_import_window_with_cap,
};
use crate::exports::{
    BackingAlias, BackingAliasResolver, GuestMemoryPin, GuestMemoryPinner, GuestVirtualAllocation,
};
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
    pinned_addrs: Arc<Mutex<Vec<(usize, usize)>>>,
}

impl CountingPinner {
    fn new(allow: Arc<AtomicBool>, acquires: Arc<AtomicUsize>, live: Arc<AtomicUsize>) -> Self {
        Self {
            allow,
            acquires,
            live,
            pinned_addrs: Arc::new(Mutex::new(Vec::new())),
        }
    }
}

impl GuestMemoryPinner for CountingPinner {
    fn pin_readable(&self, addr: usize, size: usize) -> Option<Box<dyn GuestMemoryPin>> {
        if !self.allow.load(Ordering::Acquire) {
            return None;
        }
        self.acquires.fetch_add(1, Ordering::AcqRel);
        self.live.fetch_add(1, Ordering::AcqRel);
        self.pinned_addrs.lock().unwrap().push((addr, size));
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
fn uma_backing_va_aliasing_zero_copy_remap_and_non_contiguous_fallback() {
    const PAGE_64K: usize = 64 * 1024;
    const ALIGN_4K: usize = 4 * 1024;
    const PAGE_READWRITE: u32 = 0x04;

    // Layout:
    // - `backing_pool`: 4 * 64 KiB stable MEM_PHYSICAL backing pool (pages 0..4)
    // - `dest_arena`:   2 * 64 KiB sparse MEM_PHYSICAL destination arena (pages 0..2)
    // - `static_phys`:  1 * 64 KiB static MEM_PHYSICAL reservation (NotAliased)
    let mut mem = vec![0u8; 8 * PAGE_64K];
    let backing_pool = (mem.as_ptr() as usize + (PAGE_64K - 1)) & !(PAGE_64K - 1);
    let backing_off = backing_pool - mem.as_ptr() as usize;
    let dest_arena = backing_pool + 4 * PAGE_64K;
    let dest_off = backing_off + 4 * PAGE_64K;
    let static_phys = dest_arena + 2 * PAGE_64K;

    // Seed distinct markers across backing pool pages 0..4 and dest_arena straddle bytes.
    mem[backing_off + 0x100..backing_off + 0x108].fill(0xA1);
    mem[backing_off + PAGE_64K + 0x100..backing_off + PAGE_64K + 0x108].fill(0xB2);
    mem[backing_off + 2 * PAGE_64K + 0x100..backing_off + 2 * PAGE_64K + 0x108].fill(0xC3);
    mem[backing_off + 3 * PAGE_64K + 0x100..backing_off + 3 * PAGE_64K + 0x108].fill(0xD4);
    mem[dest_off + PAGE_64K - 0x40..dest_off + PAGE_64K + 0x40].fill(0x5E);

    let query: crate::exports::VirtualAllocationQueryCallback = Arc::new(move |addr: usize| {
        if (backing_pool..backing_pool + 4 * PAGE_64K).contains(&addr) {
            Some(GuestVirtualAllocation {
                allocation_base: backing_pool,
                allocation_size: 4 * PAGE_64K,
                region_base: backing_pool,
                region_size: 4 * PAGE_64K,
                committed: true,
                protection: PAGE_READWRITE,
                is_physical: true,
            })
        } else if (dest_arena..dest_arena + 2 * PAGE_64K).contains(&addr) {
            Some(GuestVirtualAllocation {
                allocation_base: dest_arena,
                allocation_size: 2 * PAGE_64K,
                region_base: dest_arena,
                region_size: 2 * PAGE_64K,
                committed: true,
                protection: PAGE_READWRITE,
                is_physical: true,
            })
        } else if (static_phys..static_phys + PAGE_64K).contains(&addr) {
            Some(GuestVirtualAllocation {
                allocation_base: static_phys,
                allocation_size: PAGE_64K,
                region_base: static_phys,
                region_size: PAGE_64K,
                committed: true,
                protection: PAGE_READWRITE,
                is_physical: true,
            })
        } else {
            None
        }
    });

    // Dynamic alias state for `dest_arena`:
    // Mode 0: dest[0..2) -> backing[0..2) (contiguous backing A)
    // Mode 1: dest[0..2) -> backing[2..4) (contiguous backing B)
    // Mode 2: dest[0] -> backing[0], dest[1] -> backing[3] (non-contiguous across page boundary)
    // Mode 3: dest[0..2) unmapped (`NotAliased`)
    let mode = Arc::new(AtomicUsize::new(0));
    let mode_r = Arc::clone(&mode);
    let resolver: BackingAliasResolver = Arc::new(move |va: u64, size: u64| {
        let end = va.saturating_add(size.max(1));
        let d0 = dest_arena as u64;
        let d1 = (dest_arena + PAGE_64K) as u64;
        let d2 = (dest_arena + 2 * PAGE_64K) as u64;
        if va >= d2 || end <= d0 {
            return BackingAlias::NotAliased;
        }
        match mode_r.load(Ordering::Acquire) {
            0 => {
                if va >= d0 && end <= d2 {
                    BackingAlias::ContiguousBacking {
                        backing_va: (backing_pool as u64) + (va - d0),
                    }
                } else {
                    BackingAlias::NonContiguousOrUnmapped
                }
            }
            1 => {
                if va >= d0 && end <= d2 {
                    BackingAlias::ContiguousBacking {
                        backing_va: (backing_pool + 2 * PAGE_64K) as u64 + (va - d0),
                    }
                } else {
                    BackingAlias::NonContiguousOrUnmapped
                }
            }
            2 => {
                if va >= d0 && end <= d1 {
                    BackingAlias::ContiguousBacking {
                        backing_va: (backing_pool as u64) + (va - d0),
                    }
                } else if va >= d1 && end <= d2 {
                    BackingAlias::ContiguousBacking {
                        backing_va: (backing_pool + 3 * PAGE_64K) as u64 + (va - d1),
                    }
                } else {
                    BackingAlias::NonContiguousOrUnmapped
                }
            }
            _ => BackingAlias::NotAliased,
        }
    });

    let host = Arc::new(ReplayTestHost::new());
    *host.import_align.lock().unwrap() = Some(ALIGN_4K as u64);
    let buffer_addrs = Arc::new(BufferAddressRegistry::with_backing_alias_resolver(Some(
        Arc::clone(&resolver),
    )));
    let active_imports = Arc::new(ActiveHostImportRegistry::default());
    let tracker = Arc::new(UploadTracker::default());
    let acquires = Arc::new(AtomicUsize::new(0));
    let live = Arc::new(AtomicUsize::new(0));
    let pinner = Arc::new(CountingPinner::new(
        Arc::new(AtomicBool::new(true)),
        Arc::clone(&acquires),
        Arc::clone(&live),
    ));
    let uma = UmaAutoImporter::new(
        host.clone(),
        Arc::clone(&buffer_addrs),
        Some(Arc::clone(&query)),
        Some(Arc::clone(&pinner) as Arc<dyn GuestMemoryPinner>),
        true,
    )
    .with_active_host_imports(Arc::clone(&active_imports))
    .with_upload_tracker(Arc::clone(&tracker))
    .with_backing_alias_resolver(Some(Arc::clone(&resolver)));

    // 1. Contiguous sparse-arena lookup resolves zero-copy through `backing_pool`:
    //    imports ONE slab on `backing_pool` with ZERO pins/imports on `dest_arena`!
    let (buf_a, off_a, rem_a) = uma
        .resolve_or_auto_import_buffer((dest_arena + 0x100) as u64, 256)
        .expect("contiguous sparse lookup resolves zero-copy via backing_pool");
    assert_eq!(off_a, 0x100);
    assert_eq!(rem_a, (4 * PAGE_64K - 0x100) as u64);
    assert_eq!(
        host.imported_ptrs.lock().unwrap().as_slice(),
        &[(backing_pool, (4 * PAGE_64K) as u64)]
    );
    assert_eq!(host.created_buffers.load(Ordering::Relaxed), 0);
    assert_eq!(live.load(Ordering::Acquire), 1);
    assert_eq!(
        pinner.pinned_addrs.lock().unwrap().as_slice(),
        &[(backing_pool, 4 * PAGE_64K)]
    );
    // `dest_arena` is completely unreserved in `ActiveHostImportRegistry`.
    drop(
        active_imports
            .try_reserve(dest_arena, 2 * PAGE_64K)
            .expect("dest_arena must never be reserved or pinned"),
    );

    // `resolve_or_import_slab` reuses the backing-pool slab for `dest_arena` AND supports
    // `NotAliased` static `MEM_PHYSICAL`!
    assert_eq!(
        uma.resolve_or_import_slab((dest_arena + 0x200) as u64, 128),
        Some((buf_a, 0x200))
    );
    let (static_buf, static_off) = uma
        .resolve_or_import_slab((static_phys + 0x80) as u64, 128)
        .expect("NotAliased static MEM_PHYSICAL resolves zero-copy slab");
    assert_ne!(static_buf, buf_a);
    assert_eq!(static_off, 0x80);
    assert_eq!(live.load(Ordering::Acquire), 2);

    // 2. Remap `dest_arena` from backing[0..2) (A) to backing[2..4) (B):
    //    BOTH `BufferAddressRegistry::resolve_covering` and `UmaAutoImporter` IMMEDIATELY
    //    resolve `dest_arena + 0x100` to offset `2*PAGE_64K + 0x100` in the backing-pool slab
    //    with ZERO stale hits, ZERO evictions, and ZERO new imports!
    mode.store(1, Ordering::Release);
    assert_eq!(
        buffer_addrs.resolve_covering((dest_arena + 0x100) as u64, 256),
        Some((
            buf_a,
            (2 * PAGE_64K + 0x100) as u64,
            (2 * PAGE_64K - 0x100) as u64
        ))
    );
    let (buf_b, off_b, _) = uma
        .resolve_or_auto_import_buffer((dest_arena + 0x100) as u64, 256)
        .expect("remapped dest immediately resolves to backing B");
    assert_eq!(buf_b, buf_a);
    assert_eq!(off_b, (2 * PAGE_64K + 0x100) as u64);
    assert_eq!(host.import_attempts.load(Ordering::Relaxed), 2);
    assert_eq!(host.created_buffers.load(Ordering::Relaxed), 0);

    // 3. Unmap `dest_arena` (`NotAliased` and never registered at `dest_arena`):
    //    `BufferAddressRegistry` immediately returns `None` (no stale cache entry!).
    mode.store(3, Ordering::Release);
    assert_eq!(buffer_addrs.resolve((dest_arena + 0x100) as u64), None);

    // 4. Non-contiguous multi-page span (mode 2: dest[0]->backing[0], dest[1]->backing[3]):
    //    - In-page lookup on dest[1] resolves zero-copy to backing[3].
    //    - Straddling span `[dest + 64K - 0x40 .. dest + 64K + 0x40)` returns
    //      `NonContiguousOrUnmapped`, refuses `resolve_or_import_slab`, and falls back cleanly
    //      to transient-pinned `GuestVaSync` with ZERO permanent pins on `dest_arena`!
    mode.store(2, Ordering::Release);
    assert_eq!(
        buffer_addrs.resolve_covering((dest_arena + PAGE_64K + 0x100) as u64, 256),
        Some((
            buf_a,
            (3 * PAGE_64K + 0x100) as u64,
            (PAGE_64K - 0x100) as u64
        ))
    );
    assert_eq!(
        uma.resolve_or_import_slab((dest_arena + PAGE_64K - 0x40) as u64, 0x80),
        None
    );
    let imports_before_fb = host.import_attempts.load(Ordering::Relaxed);
    let (fb_buf, fb_off, fb_rem) = uma
        .resolve_or_auto_import_buffer((dest_arena + PAGE_64K - 0x40) as u64, 0x80)
        .expect("non-contiguous straddling span falls back to transient-pinned GuestVaSync");
    assert_ne!(fb_buf, buf_a);
    assert!(fb_rem >= 0x80);
    assert_eq!(
        host.import_attempts.load(Ordering::Relaxed),
        imports_before_fb
    );
    assert_eq!(host.created_buffers.load(Ordering::Relaxed), 1);
    assert_eq!(live.load(Ordering::Acquire), 2); // zero permanent pin added on dest_arena
    let mut fb_bytes = vec![0u8; 0x80];
    let mut mapped = host.map_buffer(fb_buf, fb_off, 0x80).unwrap();
    mapped.read(0, &mut fb_bytes).unwrap();
    host.unmap_buffer(mapped);
    assert_eq!(fb_bytes, vec![0x5Eu8; 0x80]);

    // 5. Remap `dest_arena` back to contiguous backing B (mode 1):
    //    Even though a GuestVaSync fallback entry exists at `dest_arena + 64K - 0x40`,
    //    `BufferAddressRegistry` translates `dest_va -> backing_va` FIRST and immediately resolves
    //    zero-copy to backing B's slab!
    mode.store(1, Ordering::Release);
    assert_eq!(
        buffer_addrs.resolve_covering((dest_arena + PAGE_64K - 0x40) as u64, 0x80),
        Some((
            buf_a,
            (3 * PAGE_64K - 0x40) as u64,
            (PAGE_64K + 0x40) as u64
        ))
    );

    // Pure 6.2 GiB arena cap check: physical window cap remains 16 MiB.
    const ARENA_BASE: u64 = 0x1_0000_0000;
    const ARENA_SIZE: u64 = 99_776 * 64 * 1024;
    let phys_cap = effective_uma_max_window(
        MAX_PHYSICAL_UMA_IMPORT_WINDOW,
        MAX_UMA_AUTO_IMPORT_WINDOW,
        ALIGN_4K as u64,
    );
    assert_eq!(phys_cap, 16 * 1024 * 1024);
    let (ws, wz) = compute_uma_auto_import_window_with_cap(
        ARENA_BASE + PAGE_64K as u64 + 128,
        112,
        ARENA_BASE,
        ARENA_SIZE,
        ALIGN_4K as u64,
        phys_cap,
    )
    .expect("16 MiB gridded physical window");
    assert_eq!((ws, wz), (ARENA_BASE, 16 * 1024 * 1024));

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
        Some(Arc::new(CountingPinner::new(
            Arc::new(AtomicBool::new(true)),
            Arc::new(AtomicUsize::new(0)),
            Arc::clone(&live),
        ))),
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
    let pinner: Arc<dyn GuestMemoryPinner> = Arc::new(CountingPinner::new(
        Arc::new(AtomicBool::new(true)),
        Arc::new(AtomicUsize::new(0)),
        Arc::clone(&live),
    ));
    let uma = UmaAutoImporter::new(
        host.clone(),
        Arc::clone(&buffer_addrs),
        Some(query),
        Some(Arc::clone(&pinner)),
        true,
    )
    .with_active_host_imports(Arc::clone(&active_imports));

    // 1. Register an evictable placed external host import on page 1 first, then create a UMA
    //    slab on page 0 (which automatically clamps its end against page 1's active import).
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
            evicted: Arc::new(AtomicBool::new(false)),
        })));
    uma.register_evictable_placed_import(Arc::downgrade(&placed_slot));
    let (_slab_buf, _, _) = uma
        .resolve_or_auto_import_buffer((page0 + 64) as u64, 128)
        .expect("page 0 UMA import succeeds and clamps cleanly before page 1");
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
            evicted: Arc::new(AtomicBool::new(false)),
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
