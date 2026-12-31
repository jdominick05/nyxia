use std::sync::Arc;

use crate::error::OsError;
use crate::memory::{
    ALLOCATION_GRANULARITY, HostMemory, MemoryProtection, PhysicalMapping, VirtualRegion,
};
use crate::physical::PhysicalSection;
use crate::watch::PageWatch;

use super::{WindowsMemory, WindowsPageWatch, is_within_guest_va_limit, load_virtual_alloc2};

#[cfg(target_pointer_width = "64")]
use super::{GUEST_GPU_VA_CEILING, GUEST_GPU_VA_PREFERRED_FLOOR};

fn assert_region_within_40bit_va(region: &VirtualRegion, expected_size: usize, align: usize) {
    let eff_align = if align == 0 {
        ALLOCATION_GRANULARITY
    } else {
        align
    };
    assert_ne!(region.base(), 0, "reservation base must be non-zero");
    assert_eq!(region.size(), expected_size);
    assert_eq!(
        region.base() % eff_align,
        0,
        "base {:#x} is not aligned to {eff_align:#x}",
        region.base()
    );
    #[cfg(target_pointer_width = "64")]
    {
        let end = region
            .base()
            .checked_add(region.size())
            .expect("region base + size must not overflow");
        assert!(
            end <= GUEST_GPU_VA_CEILING,
            "reservation [{:#x}, {end:#x}) exceeds 40-bit GPU VA ceiling ({:#x})",
            region.base(),
            GUEST_GPU_VA_CEILING
        );
    }
}

#[cfg(target_pointer_width = "64")]
#[test]
fn guest_va_limit_helper_checks_exact_40bit_boundaries() {
    let g = ALLOCATION_GRANULARITY;
    assert!(is_within_guest_va_limit(g, g));
    assert!(is_within_guest_va_limit(GUEST_GPU_VA_CEILING - g, g));
    assert!(!is_within_guest_va_limit(GUEST_GPU_VA_CEILING - g, 2 * g));
    assert!(!is_within_guest_va_limit(GUEST_GPU_VA_CEILING, g));
    assert!(!is_within_guest_va_limit(GUEST_GPU_VA_CEILING + g, g));
    assert!(!is_within_guest_va_limit(usize::MAX - (g - 1), 2 * g));
}

#[cfg(target_pointer_width = "64")]
#[test]
fn default_and_large_alignment_reservations_stay_within_40bit_va() {
    assert!(
        load_virtual_alloc2().is_some(),
        "VirtualAlloc2 must resolve from kernelbase.dll on Windows 10 1803+"
    );

    let mem = WindowsMemory::new();
    let g = ALLOCATION_GRANULARITY;
    let align_2m = 2 * 1024 * 1024;
    let align_4m = 4 * 1024 * 1024;

    let cases: &[(usize, usize)] = &[
        (g, 0),
        (4 * g, g),
        (g, align_2m),
        (align_2m, align_2m),
        (g, align_4m),
        (align_4m, align_4m),
        (2 * align_4m, align_2m),
    ];

    for &(size, align) in cases {
        let r = mem.reserve(size, align).unwrap();
        assert_region_within_40bit_va(&r, size, align);
        mem.commit(&r, 0, mem.page_size(), MemoryProtection::ReadWrite)
            .unwrap();
        // SAFETY: first page of `r` was just committed ReadWrite.
        unsafe {
            *r.as_mut_ptr() = 0xA5;
            assert_eq!(*r.as_ptr(), 0xA5);
        }
        mem.free(r).unwrap();

        let r_at = mem.reserve_at(None, size, align).unwrap();
        assert_region_within_40bit_va(&r_at, size, align);
        mem.free(r_at).unwrap();

        let r_phys = mem.reserve_physical_at(None, size, align).unwrap();
        assert_region_within_40bit_va(&r_phys, size, align);
        mem.free(r_phys).unwrap();
    }
}

/// Device addresses of buffers come from the low end, and the title knows buffers by them.
#[cfg(target_pointer_width = "64")]
#[test]
fn reservations_without_a_hint_stay_clear_of_low_device_addresses() {
    let mem = WindowsMemory::new();
    let g = ALLOCATION_GRANULARITY;
    for (size, align) in [(g, 0), (3 * g, g), (64 << 20, 2 << 20), (4 << 30, g)] {
        let plain = mem.reserve(size, align).unwrap();
        let watched = mem.reserve_watched(size, align).unwrap();
        let physical = mem.reserve_physical_at(None, size, align.max(g)).unwrap();
        for region in [plain, watched, physical] {
            assert_region_within_40bit_va(&region, size, align);
            assert!(
                region.base() >= GUEST_GPU_VA_PREFERRED_FLOOR,
                "{:#x} is among the low addresses",
                region.base()
            );
            mem.free(region).unwrap();
        }
    }
}

#[cfg(target_pointer_width = "64")]
#[test]
fn reserve_at_and_physical_hints_enforce_40bit_va_ceiling() {
    let mem = WindowsMemory::new();
    let g = ALLOCATION_GRANULARITY;
    let above_hints = [
        GUEST_GPU_VA_CEILING,
        GUEST_GPU_VA_CEILING + 0x0000_00C7_0000_0000,
        GUEST_GPU_VA_CEILING - g, // straddles ceiling when size == 2 * g
    ];

    for &hint in &above_hints {
        let r = mem.reserve_at(Some(hint), 2 * g, g).unwrap();
        assert_region_within_40bit_va(&r, 2 * g, g);
        assert_ne!(r.base(), hint);
        mem.free(r).unwrap();

        let r_phys = mem.reserve_physical_at(Some(hint), 2 * g, g).unwrap();
        assert_region_within_40bit_va(&r_phys, 2 * g, g);
        assert_ne!(r_phys.base(), hint);
        mem.free(r_phys).unwrap();
    }

    // Busy in-ceiling hint falls back within 40-bit space.
    let busy = mem.reserve(2 * g, g).unwrap();
    assert_region_within_40bit_va(&busy, 2 * g, g);
    let fallback = mem.reserve_at(Some(busy.base()), 2 * g, g).unwrap();
    assert_region_within_40bit_va(&fallback, 2 * g, g);
    assert_ne!(fallback.base(), busy.base());
    let phys_fallback = mem
        .reserve_physical_at(Some(busy.base()), 2 * g, g)
        .unwrap();
    assert_region_within_40bit_va(&phys_fallback, 2 * g, g);
    assert_ne!(phys_fallback.base(), busy.base());

    let reusable_hint = fallback.base();
    mem.free(phys_fallback).unwrap();
    mem.free(fallback).unwrap();
    mem.free(busy).unwrap();

    // An uncontested in-ceiling hint stays within 40-bit space for both ordinary and
    // physical placeholder reservations.
    let in_range = mem.reserve_at(Some(reusable_hint), 2 * g, g).unwrap();
    assert_region_within_40bit_va(&in_range, 2 * g, g);
    mem.free(in_range).unwrap();

    let phys_in_range = mem
        .reserve_physical_at(Some(reusable_hint), 2 * g, g)
        .unwrap();
    assert_region_within_40bit_va(&phys_in_range, 2 * g, g);
    mem.free(phys_in_range).unwrap();
}

#[cfg(target_pointer_width = "64")]
#[test]
fn reserve_watched_stays_within_40bit_va_and_reports_dirty_pages() {
    let mem = WindowsMemory::new();
    let watch = WindowsPageWatch::new();
    let page = mem.page_size();
    let g = ALLOCATION_GRANULARITY;
    let align_2m = 2 * 1024 * 1024;
    let align_4m = 4 * 1024 * 1024;

    for &(size, align) in &[(g, 0), (g, align_2m), (align_4m, align_4m)] {
        let region = mem.reserve_watched(size, align).unwrap();
        assert!(region.is_write_watched());
        assert_region_within_40bit_va(&region, size, align);

        mem.commit(&region, 0, page * 4, MemoryProtection::ReadWrite)
            .unwrap();
        let handle = watch.register_watch(&region, None).unwrap();
        watch.reset_dirty_pages(&handle).unwrap();

        let page1 = region.base() + page;
        let page3 = region.base() + page * 3;
        // SAFETY: pages 0..4 are committed ReadWrite inside `region`.
        unsafe {
            *(page1 as *mut u8) = 0x33;
            *(page3 as *mut u8) = 0x77;
        }

        let dirty = watch.poll_dirty_pages(&handle, true).unwrap();
        assert!(
            dirty.contains(&page1) && dirty.contains(&page3),
            "expected dirty pages {page1:#x} and {page3:#x}, got {dirty:x?}"
        );
        let after_reset = watch.poll_dirty_pages(&handle, false).unwrap();
        assert!(
            after_reset.is_empty(),
            "expected empty dirty list after reset, got {after_reset:x?}"
        );

        watch.unregister_watch(handle).unwrap();
        mem.free(region).unwrap();
    }
}

#[cfg(target_pointer_width = "64")]
#[test]
fn physical_40bit_large_alignment_maps_splits_and_coalesces_cleanly() {
    let mem = WindowsMemory::new();
    let g = ALLOCATION_GRANULARITY;
    let align_2m = 2 * 1024 * 1024;
    let align_4m = 4 * 1024 * 1024;

    for &align in &[align_2m, align_4m] {
        let total = 4 * g;
        let sec = Arc::new(PhysicalSection::allocate(total).unwrap());
        let region = mem.reserve_physical_at(None, total, align).unwrap();
        assert_region_within_40bit_va(&region, total, align);

        let full_run = PhysicalMapping {
            va_offset: 0,
            len: total,
            section: Arc::clone(&sec),
            section_offset: 0,
        };
        mem.map_physical_runs(&region, 0, total, &[full_run])
            .unwrap();

        // SAFETY: all 4 x 64 KiB pages are mapped RW.
        unsafe {
            for i in 0..4 {
                *region.as_mut_ptr().add(i * g) = 0x40 + i as u8;
            }
        }

        // Unmap interior pages 1..3 (split) and coalesce them back on unmap.
        mem.unmap_physical(&region, g, 2 * g).unwrap();
        {
            let guard = mem.placeholders.lock().unwrap();
            let res = guard.get(&region.base()).unwrap();
            let free: Vec<(usize, usize)> = res
                .free_placeholders
                .iter()
                .map(|(&k, &v)| (k, v))
                .collect();
            assert_eq!(free, vec![(region.base() + g, 2 * g)]);
        }

        // Remap pages 1..3 reversed against section pages 3 and 0.
        let remap = [
            PhysicalMapping {
                va_offset: g,
                len: g,
                section: Arc::clone(&sec),
                section_offset: (3 * g) as u64,
            },
            PhysicalMapping {
                va_offset: 2 * g,
                len: g,
                section: Arc::clone(&sec),
                section_offset: 0,
            },
        ];
        mem.map_physical_runs(&region, g, 2 * g, &remap).unwrap();

        // SAFETY: all 4 pages are mapped RW with expected aliases.
        unsafe {
            assert_eq!(*region.as_ptr(), 0x40);
            assert_eq!(*region.as_ptr().add(g), 0x43);
            assert_eq!(*region.as_ptr().add(2 * g), 0x40);
            assert_eq!(*region.as_ptr().add(3 * g), 0x43);
        }

        // Unmap all and verify full coalescing back to a single placeholder before free.
        mem.unmap_physical(&region, 0, total).unwrap();
        {
            let guard = mem.placeholders.lock().unwrap();
            let res = guard.get(&region.base()).unwrap();
            let free: Vec<(usize, usize)> = res
                .free_placeholders
                .iter()
                .map(|(&k, &v)| (k, v))
                .collect();
            assert_eq!(free, vec![(region.base(), total)]);
        }

        mem.free(region).unwrap();
    }
}

#[cfg(target_pointer_width = "64")]
#[test]
fn bounded_reservation_fails_closed_when_impossible_below_40bit_va() {
    let mem = WindowsMemory::new();
    let g = ALLOCATION_GRANULARITY;

    // Alignment == 1 TiB cannot be satisfied strictly below 1 TiB; must fail closed
    // instead of falling back to an unbounded above-40-bit `VirtualAlloc`.
    match mem.reserve(g, GUEST_GPU_VA_CEILING) {
        Err(OsError::OutOfMemory) => {}
        Ok(region) => {
            let base = region.base();
            let _ = mem.free(region);
            panic!("expected fail-closed OutOfMemory, got reservation at {base:#x}");
        }
        Err(other) => panic!("expected OutOfMemory, got {other:?}"),
    }

    // Size == 1 TiB cannot fit below 1 TiB (low 64 KiB + process image occupy range).
    match mem.reserve(GUEST_GPU_VA_CEILING, g) {
        Err(OsError::OutOfMemory) => {}
        Ok(region) => {
            let base = region.base();
            let _ = mem.free(region);
            panic!("expected fail-closed OutOfMemory, got 1 TiB reservation at {base:#x}");
        }
        Err(other) => panic!("expected OutOfMemory, got {other:?}"),
    }

    // Physical placeholder reservations must also fail closed below 1 TiB.
    match mem.reserve_physical_at(None, g, GUEST_GPU_VA_CEILING) {
        Err(OsError::OutOfMemory) => {}
        Ok(region) => {
            let base = region.base();
            let _ = mem.free(region);
            panic!("expected fail-closed OutOfMemory for physical placeholder, got {base:#x}");
        }
        Err(other) => panic!("expected OutOfMemory, got {other:?}"),
    }
}

#[test]
fn placeholder_views_and_private_blocks_stay_64k_granular() {
    let g = ALLOCATION_GRANULARITY;
    let mem = WindowsMemory::new();
    let total = 7 * g;
    let sec = Arc::new(PhysicalSection::allocate(4 * g).unwrap());
    let region = mem.reserve_physical_at(None, total, g).unwrap();
    let base = region.base();

    // Map a 4 x 64 KiB contiguous physical run at pages 0..4.
    let run = PhysicalMapping {
        va_offset: 0,
        len: 4 * g,
        section: Arc::clone(&sec),
        section_offset: 0,
    };
    mem.map_physical_runs(&region, 0, 4 * g, &[run]).unwrap();

    // Commit a 3 x 64 KiB private range at pages 4..7 in a single call.
    mem.commit(&region, 4 * g, 3 * g, MemoryProtection::ReadWrite)
        .unwrap();

    {
        let guard = mem.placeholders.lock().unwrap();
        let res = guard.get(&base).expect("tracked placeholder reservation");
        assert_eq!(res.mapped_views.len(), 4);
        for i in 0..4 {
            let va = base + i * g;
            let view = res.mapped_views.get(&va).expect("per-64K mapped view");
            assert!(va.is_multiple_of(g));
            assert_eq!(view.len, g);
            assert!(Arc::ptr_eq(&view.section, &sec));
            assert_eq!(view.section_offset, (i * g) as u64);
        }
        assert_eq!(res.private_blocks.len(), 3);
        for i in 0..3 {
            let va = base + (4 + i) * g;
            let &block_len = res.private_blocks.get(&va).expect("per-64K private block");
            assert!(va.is_multiple_of(g));
            assert_eq!(block_len, g);
        }
        assert!(res.free_placeholders.is_empty());
    }

    // Write sentinels to untouched physical pages (0, 2, 3) and private pages (4, 6).
    // SAFETY: all 7 pages are mapped/committed RW.
    unsafe {
        *region.as_mut_ptr() = 0x10;
        *region.as_mut_ptr().add(2 * g) = 0x12;
        *region.as_mut_ptr().add(3 * g) = 0x13;
        *region.as_mut_ptr().add(4 * g) = 0x24;
        *region.as_mut_ptr().add(6 * g) = 0x26;
    }

    // Unmap interior physical page 1; sibling views 0, 2, 3 must remain untouched 64 KiB entries.
    mem.unmap_physical(&region, g, g).unwrap();
    {
        let guard = mem.placeholders.lock().unwrap();
        let res = guard.get(&base).unwrap();
        let view_keys: Vec<usize> = res.mapped_views.keys().copied().collect();
        assert_eq!(view_keys, vec![base, base + 2 * g, base + 3 * g]);
        assert!(res.mapped_views.values().all(|v| v.len == g));
        let free: Vec<(usize, usize)> = res
            .free_placeholders
            .iter()
            .map(|(&k, &v)| (k, v))
            .collect();
        assert_eq!(free, vec![(base + g, g)]);
        assert_eq!(res.private_blocks.len(), 3);
        assert!(res.private_blocks.values().all(|&l| l == g));
    }

    // Replace interior private page 5 with a physical view; private pages 4 and 6 survive.
    let replace_p5 = PhysicalMapping {
        va_offset: 5 * g,
        len: g,
        section: Arc::clone(&sec),
        section_offset: 0,
    };
    mem.map_physical_runs(&region, 5 * g, g, &[replace_p5])
        .unwrap();
    {
        let guard = mem.placeholders.lock().unwrap();
        let res = guard.get(&base).unwrap();
        let pb_keys: Vec<usize> = res.private_blocks.keys().copied().collect();
        assert_eq!(pb_keys, vec![base + 4 * g, base + 6 * g]);
        assert!(res.private_blocks.values().all(|&l| l == g));
        let view_keys: Vec<usize> = res.mapped_views.keys().copied().collect();
        assert_eq!(
            view_keys,
            vec![base, base + 2 * g, base + 3 * g, base + 5 * g]
        );
        assert!(res.mapped_views.values().all(|v| v.len == g));
    }
    // SAFETY: pages 0, 2, 3, 4, 5, 6 are live RW; page 5 aliases `sec[0..64K)` (same as page 0).
    unsafe {
        assert_eq!(*region.as_ptr(), 0x10);
        assert_eq!(*region.as_ptr().add(2 * g), 0x12);
        assert_eq!(*region.as_ptr().add(3 * g), 0x13);
        assert_eq!(*region.as_ptr().add(4 * g), 0x24);
        assert_eq!(*region.as_ptr().add(5 * g), 0x10);
        assert_eq!(*region.as_ptr().add(6 * g), 0x26);
    }

    // Verify `protect_placeholder_range` rolls back earlier chunks when a later chunk fails
    // on a free placeholder: page 0 is RW mapped while page 1 is an unmapped free placeholder.
    let err = mem.protect(&region, 0, 2 * g, MemoryProtection::ReadOnly);
    assert!(matches!(err, Err(OsError::Io(_))));
    // If rollback restored page 0 to `PAGE_READWRITE`, writing to page 0 succeeds without fault.
    // SAFETY: page 0 is mapped RW after rollback.
    unsafe {
        *region.as_mut_ptr() = 0x5A;
        assert_eq!(*region.as_ptr(), 0x5A);
    }

    mem.free(region).unwrap();
    assert!(mem.placeholders.lock().unwrap().is_empty());
}

#[test]
fn high_res_timer_guard_refcounts_begin_and_end() {
    let count = std::sync::Mutex::new(0usize);
    let mut begins = 0usize;
    let mut ends = 0usize;

    assert!(super::acquire_high_res_timer_with(&count, || {
        begins += 1;
        true
    }));
    assert_eq!(*count.lock().unwrap(), 1);
    assert_eq!(begins, 1);

    // Second acquire increments without re-entering OS call.
    assert!(super::acquire_high_res_timer_with(&count, || {
        begins += 1;
        true
    }));
    assert_eq!(*count.lock().unwrap(), 2);
    assert_eq!(begins, 1);

    // First release decrements without exiting OS call.
    super::release_high_res_timer_with(&count, || {
        ends += 1;
    });
    assert_eq!(*count.lock().unwrap(), 1);
    assert_eq!(ends, 0);

    // Last release exits OS call exactly once.
    super::release_high_res_timer_with(&count, || {
        ends += 1;
    });
    assert_eq!(*count.lock().unwrap(), 0);
    assert_eq!(ends, 1);

    // Extra release is a safe no-op.
    super::release_high_res_timer_with(&count, || {
        ends += 1;
    });
    assert_eq!(*count.lock().unwrap(), 0);
    assert_eq!(ends, 1);

    // Failed acquire leaves refcount unchanged at 0.
    assert!(!super::acquire_high_res_timer_with(&count, || false));
    assert_eq!(*count.lock().unwrap(), 0);

    // Real OS guard acquire/drop succeeds cleanly.
    let g1 = super::HighResTimerGuard::acquire();
    let g2 = super::HighResTimerGuard::acquire();
    assert!(g1.is_active());
    assert!(g2.is_active());
    drop(g1);
    drop(g2);
}

#[test]
fn page_watch_poll_dirty_pages_handles_zero_small_exact_and_overflow_with_reset_modes() {
    use std::collections::BTreeSet;
    use std::sync::atomic::{AtomicUsize, Ordering};

    let mem = WindowsMemory::new();
    let watch = WindowsPageWatch::new();
    let page = mem.page_size();
    // 1024 pages (4 MiB on 4 KiB pages) so we can exercise 0, <512, 512, and >512 dirty pages.
    let total_pages = 1024usize;
    let region_size = (total_pages * page)
        .div_ceil(ALLOCATION_GRANULARITY)
        .saturating_mul(ALLOCATION_GRANULARITY);
    let region = mem.reserve_watched(region_size, 0).unwrap();
    mem.commit(&region, 0, total_pages * page, MemoryProtection::ReadWrite)
        .unwrap();

    let cb_hits = Arc::new(AtomicUsize::new(0));
    let cb_hits_clone = Arc::clone(&cb_hits);
    let handle = watch
        .register_watch(
            &region,
            Some(Arc::new(move |_| {
                cb_hits_clone.fetch_add(1, Ordering::Relaxed);
            })),
        )
        .unwrap();

    watch.reset_dirty_pages(&handle).unwrap();

    // 0 dirty pages with reset=false and reset=true must never grow the scratch buffer.
    assert!(watch.poll_dirty_pages(&handle, false).unwrap().is_empty());
    assert!(watch.poll_dirty_pages(&handle, true).unwrap().is_empty());
    assert_eq!(cb_hits.load(Ordering::Relaxed), 0);
    assert!(watch.scratch.lock().unwrap().is_empty());

    let touch_pages = |indices: &[usize]| -> BTreeSet<usize> {
        let mut expected = BTreeSet::new();
        for &idx in indices {
            let addr = region.base() + idx * page;
            // SAFETY: `idx < total_pages` and `0..total_pages` are committed ReadWrite.
            unsafe {
                *(addr as *mut u8) = (idx & 0xFF) as u8;
            }
            expected.insert(addr);
        }
        expected
    };

    // < 512 dirty pages (19 pages), reset=false must preserve dirty bits without growing
    // the scratch buffer; reset=true atomically fetches and clears.
    let small_indices: Vec<usize> = (0..19).map(|i| i * 37).collect();
    let small_expected = touch_pages(&small_indices);

    cb_hits.store(0, Ordering::Relaxed);
    let poll_no_reset_1 = watch.poll_dirty_pages(&handle, false).unwrap();
    assert_eq!(poll_no_reset_1.len(), small_expected.len());
    assert_eq!(
        poll_no_reset_1.iter().copied().collect::<BTreeSet<_>>(),
        small_expected
    );
    assert_eq!(cb_hits.load(Ordering::Relaxed), small_expected.len());
    assert!(watch.scratch.lock().unwrap().is_empty());

    let poll_no_reset_2 = watch.poll_dirty_pages(&handle, false).unwrap();
    assert_eq!(poll_no_reset_2.len(), small_expected.len());
    assert_eq!(
        poll_no_reset_2.iter().copied().collect::<BTreeSet<_>>(),
        small_expected
    );

    let poll_reset = watch.poll_dirty_pages(&handle, true).unwrap();
    assert_eq!(poll_reset.len(), small_expected.len());
    assert_eq!(
        poll_reset.iter().copied().collect::<BTreeSet<_>>(),
        small_expected
    );
    assert!(watch.poll_dirty_pages(&handle, false).unwrap().is_empty());

    // Exactly 512 dirty pages (stack probe boundary).
    let boundary_indices: Vec<usize> = (0..512).collect();
    let boundary_expected = touch_pages(&boundary_indices);

    let boundary_no_reset = watch.poll_dirty_pages(&handle, false).unwrap();
    assert_eq!(boundary_no_reset.len(), 512);
    assert_eq!(
        boundary_no_reset.iter().copied().collect::<BTreeSet<_>>(),
        boundary_expected
    );

    let boundary_reset = watch.poll_dirty_pages(&handle, true).unwrap();
    assert_eq!(boundary_reset.len(), 512);
    assert_eq!(
        boundary_reset.iter().copied().collect::<BTreeSet<_>>(),
        boundary_expected
    );
    assert!(watch.poll_dirty_pages(&handle, false).unwrap().is_empty());

    // > 512 dirty pages (700 pages): exercises full-buffer fallback for both reset modes.
    let large_indices: Vec<usize> = (0..700).collect();
    let large_expected = touch_pages(&large_indices);

    cb_hits.store(0, Ordering::Relaxed);
    let large_no_reset_1 = watch.poll_dirty_pages(&handle, false).unwrap();
    assert_eq!(large_no_reset_1.len(), 700);
    assert_eq!(
        large_no_reset_1.iter().copied().collect::<BTreeSet<_>>(),
        large_expected
    );
    assert_eq!(cb_hits.load(Ordering::Relaxed), 700);

    // Second poll with reset=false must still see all 700 pages (no hidden reset).
    let large_no_reset_2 = watch.poll_dirty_pages(&handle, false).unwrap();
    assert_eq!(large_no_reset_2.len(), 700);
    assert_eq!(
        large_no_reset_2.iter().copied().collect::<BTreeSet<_>>(),
        large_expected
    );

    // Poll with reset=true must return all 700 pages (first 512 + remaining 188) and clear.
    let large_reset = watch.poll_dirty_pages(&handle, true).unwrap();
    assert_eq!(large_reset.len(), 700);
    assert_eq!(
        large_reset.iter().copied().collect::<BTreeSet<_>>(),
        large_expected
    );
    assert!(watch.poll_dirty_pages(&handle, false).unwrap().is_empty());

    watch.unregister_watch(handle).unwrap();
    mem.free(region).unwrap();
}

#[test]
fn page_watch_poll_dirty_pages_in_range_preserves_other_dirty_pages_and_validates_bounds() {
    let mem = WindowsMemory::new();
    let watch = WindowsPageWatch::new();
    let page = mem.page_size();
    let region_size = (page * 8)
        .div_ceil(ALLOCATION_GRANULARITY)
        .saturating_mul(ALLOCATION_GRANULARITY);
    let region = mem.reserve_watched(region_size, 0).unwrap();
    mem.commit(&region, 0, region_size, MemoryProtection::ReadWrite)
        .unwrap();

    let handle = watch.register_watch(&region, None).unwrap();
    watch.reset_dirty_pages(&handle).unwrap();

    let page1 = region.base() + page;
    let page6 = region.base() + page * 6;
    // SAFETY: pages 0..8 are committed ReadWrite inside `region`.
    unsafe {
        *(page1 as *mut u8) = 0x11;
        *(page6 as *mut u8) = 0x66;
    }

    // Non-reset peek of first half returns only page 1 and leaves both halves dirty.
    assert_eq!(
        watch
            .poll_dirty_pages_in_range(&handle, 0, page * 4, false)
            .unwrap(),
        vec![page1]
    );

    // Atomic take of first half clears only [0..4*page), leaving page 6 dirty.
    assert_eq!(
        watch
            .poll_dirty_pages_in_range(&handle, 0, page * 4, true)
            .unwrap(),
        vec![page1]
    );
    assert!(
        watch
            .poll_dirty_pages_in_range(&handle, 0, page * 4, false)
            .unwrap()
            .is_empty()
    );
    assert_eq!(watch.poll_dirty_pages(&handle, false).unwrap(), vec![page6]);

    // Atomic take of second half observes page 6 and clears it.
    assert_eq!(
        watch
            .poll_dirty_pages_in_range(&handle, page * 4, page * 4, true)
            .unwrap(),
        vec![page6]
    );
    assert!(watch.poll_dirty_pages(&handle, false).unwrap().is_empty());

    // Invalid subranges fail with InvalidArgument / InvalidAddress before touching the OS.
    assert!(matches!(
        watch.poll_dirty_pages_in_range(&handle, 0, 0, true),
        Err(OsError::InvalidArgument(_))
    ));
    assert!(matches!(
        watch.poll_dirty_pages_in_range(&handle, 1, page, true),
        Err(OsError::InvalidArgument(_))
    ));
    assert!(matches!(
        watch.poll_dirty_pages_in_range(&handle, 0, page + 1, true),
        Err(OsError::InvalidArgument(_))
    ));
    assert!(matches!(
        watch.poll_dirty_pages_in_range(&handle, region_size, page, true),
        Err(OsError::InvalidAddress)
    ));
    assert!(matches!(
        watch.poll_dirty_pages_in_range(&handle, usize::MAX - page + 1, page, true),
        Err(OsError::InvalidArgument(_))
    ));

    watch.unregister_watch(handle).unwrap();
    assert!(matches!(
        watch.poll_dirty_pages_in_range(&handle, 0, page, true),
        Err(OsError::InvalidAddress)
    ));
    mem.free(region).unwrap();
}
