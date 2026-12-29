use std::sync::Arc;

use nyxia_os::{
    ALLOCATION_GRANULARITY, HostClock, HostMemory, PhysicalMapping, PhysicalSection, default_clock,
    default_memory,
};
use nyxia_vfs::{LooseDirVfs, TitleVfs};

use super::{PhysicalMapTargetOutcome, PhysicalPageMappingOp};
use crate::kernel::{
    ERROR_INVALID_ADDRESS, ERROR_INVALID_PARAMETER, KernelContext, MEM_COMMIT, MEM_RELEASE,
    MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, get_last_error,
};
use crate::trace::{
    HLE_TRACE_CAPACITY, HLE_XBOX_PAGE_MAPPINGS_TRACE_LIMIT, clear_hle_trace,
    hle_trace_stderr_enabled, lock_trace_for_test, recent_hle_calls, set_hle_trace_stderr,
};

struct TraceRestoreGuard {
    prev: bool,
}

impl Drop for TraceRestoreGuard {
    fn drop(&mut self) {
        clear_hle_trace();
        set_hle_trace_stderr(self.prev);
    }
}

fn recent_xbox_page_mapping_traces() -> Vec<String> {
    // The ring is shared by the whole process. Tests on other threads write to it too while
    // tracing is on, and every entry names the thread that wrote it.
    let own_thread = format!("{:?}]", std::thread::current().id());
    recent_hle_calls(HLE_TRACE_CAPACITY)
        .into_iter()
        .filter(|line| line.contains(&own_thread))
        .filter(|line| line.contains("apply_xbox_page_mappings rejected "))
        .collect()
}

fn assert_line_has_no_hex_addr(line: &str, addrs: &[u64]) {
    for &addr in addrs {
        if addr == 0 {
            continue;
        }
        let lower = format!("{addr:x}");
        let upper = format!("{addr:X}");
        assert!(
            !line.contains(&lower) && !line.contains(&upper),
            "trace line must not expose raw guest address ({lower}): {line}"
        );
    }
}

fn test_kernel() -> Arc<KernelContext> {
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let dir = std::env::temp_dir().join(format!(
        "nyxia-hle-vm-map-{}-{}",
        std::process::id(),
        SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let vfs: Arc<dyn TitleVfs> = Arc::new(LooseDirVfs::open(&dir).unwrap());
    let _ = std::fs::remove_dir_all(&dir);
    let mem: Arc<dyn HostMemory> = Arc::from(default_memory());
    let clock: Arc<dyn HostClock> = Arc::from(default_clock());
    KernelContext::new(vfs, mem, clock)
}

#[test]
fn physical_backing_runs_split_coalesce_cross_section_and_release() {
    let ctx = test_kernel();
    let pages = 6usize;
    let total = pages * ALLOCATION_GRANULARITY;

    let backing = ctx.virtual_alloc_physical(0, total, 0);
    let dest = ctx.virtual_alloc_physical(0, total, 0);
    assert_ne!(backing, 0);
    assert_ne!(dest, 0);

    // Two distinct sections backing pages 0..3 and 3..6 (cross-section boundary).
    let sec_a = Arc::new(PhysicalSection::allocate(3 * ALLOCATION_GRANULARITY).unwrap());
    let sec_b = Arc::new(PhysicalSection::allocate(3 * ALLOCATION_GRANULARITY).unwrap());
    let runs = [
        PhysicalMapping {
            va_offset: 0,
            len: 3 * ALLOCATION_GRANULARITY,
            section: Arc::clone(&sec_a),
            section_offset: 0,
        },
        PhysicalMapping {
            va_offset: 3 * ALLOCATION_GRANULARITY,
            len: 3 * ALLOCATION_GRANULARITY,
            section: Arc::clone(&sec_b),
            section_offset: 0,
        },
    ];
    assert_eq!(
        ctx.map_physical_runs(backing, total, &runs),
        PhysicalMapTargetOutcome::Mapped
    );

    // Resolving across the section boundary yields 2 contiguous runs tiling 0..4*64K.
    let cross = ctx
        .resolve_physical_runs(
            backing + 2 * ALLOCATION_GRANULARITY,
            3 * ALLOCATION_GRANULARITY,
        )
        .expect("cross-section backing span must resolve");
    assert_eq!(cross.len(), 2);
    assert_eq!(cross[0].va_offset, 0);
    assert_eq!(cross[0].len, ALLOCATION_GRANULARITY);
    assert_eq!(cross[0].section_offset, (2 * ALLOCATION_GRANULARITY) as u64);
    assert!(Arc::ptr_eq(&cross[0].section, &sec_a));
    assert_eq!(cross[1].va_offset, ALLOCATION_GRANULARITY);
    assert_eq!(cross[1].len, 2 * ALLOCATION_GRANULARITY);
    assert_eq!(cross[1].section_offset, 0);
    assert!(Arc::ptr_eq(&cross[1].section, &sec_b));

    // Alias all 6 pages into `dest`.
    assert!(ctx.apply_xbox_page_mappings(&[PhysicalPageMappingOp::Map {
        dest_va: dest as u64,
        backing_va: backing as u64,
        byte_len: total as u64,
    }]));
    for p in 0..pages {
        unsafe {
            *(backing as *mut u8).add(p * ALLOCATION_GRANULARITY) = 0x40 + p as u8;
            assert_eq!(
                *(dest as *const u8).add(p * ALLOCATION_GRANULARITY),
                0x40 + p as u8
            );
        }
    }

    // Unmap interior slice (pages 2..4) and verify split geometry & surviving data.
    assert!(
        ctx.apply_xbox_page_mappings(&[PhysicalPageMappingOp::Unmap {
            dest_va: (dest + 2 * ALLOCATION_GRANULARITY) as u64,
            byte_len: (2 * ALLOCATION_GRANULARITY) as u64,
        }])
    );
    let left = ctx.query_virtual_allocation(dest).unwrap();
    assert_eq!(left.region_base, dest);
    assert_eq!(left.region_size, 2 * ALLOCATION_GRANULARITY);
    assert!(left.committed);
    assert_eq!(left.protection, PAGE_READWRITE);
    let hole = ctx
        .query_virtual_allocation(dest + 2 * ALLOCATION_GRANULARITY)
        .unwrap();
    assert_eq!(hole.region_base, dest + 2 * ALLOCATION_GRANULARITY);
    assert_eq!(hole.region_size, 2 * ALLOCATION_GRANULARITY);
    assert!(!hole.committed);
    assert_eq!(hole.protection, PAGE_NOACCESS);
    let right = ctx
        .query_virtual_allocation(dest + 4 * ALLOCATION_GRANULARITY)
        .unwrap();
    assert_eq!(right.region_base, dest + 4 * ALLOCATION_GRANULARITY);
    assert_eq!(right.region_size, 2 * ALLOCATION_GRANULARITY);
    assert!(right.committed);
    assert_eq!(right.protection, PAGE_READWRITE);

    // Surviving pages remain live-aliased.
    for p in [0usize, 1, 4, 5] {
        unsafe {
            let marker = 0x90 + p as u8;
            *(backing as *mut u8).add(p * ALLOCATION_GRANULARITY) = marker;
            assert_eq!(*(dest as *const u8).add(p * ALLOCATION_GRANULARITY), marker);
        }
    }

    // Check `physical_runs` splits cleanly inside `dest`.
    {
        let guard = ctx.virtual_memory.read().unwrap();
        let alloc = guard.allocations.get(&dest).unwrap();
        let keys: Vec<usize> = alloc.physical_runs.keys().copied().collect();
        assert_eq!(
            keys,
            vec![0, 4 * ALLOCATION_GRANULARITY],
            "interior unmap must leave prefix and suffix runs"
        );
        assert_eq!(alloc.physical_runs[&0].len, 2 * ALLOCATION_GRANULARITY);
        assert!(Arc::ptr_eq(&alloc.physical_runs[&0].section, &sec_a));
        assert_eq!(alloc.physical_runs[&0].section_offset, 0);
        assert_eq!(
            alloc.physical_runs[&(4 * ALLOCATION_GRANULARITY)].len,
            2 * ALLOCATION_GRANULARITY
        );
        assert!(Arc::ptr_eq(
            &alloc.physical_runs[&(4 * ALLOCATION_GRANULARITY)].section,
            &sec_b
        ));
        assert_eq!(
            alloc.physical_runs[&(4 * ALLOCATION_GRANULARITY)].section_offset,
            ALLOCATION_GRANULARITY as u64
        );
    }

    // Remap hole (pages 2..4) and verify coalescing back to exactly 2 section runs.
    assert!(ctx.apply_xbox_page_mappings(&[PhysicalPageMappingOp::Map {
        dest_va: (dest + 2 * ALLOCATION_GRANULARITY) as u64,
        backing_va: (backing + 2 * ALLOCATION_GRANULARITY) as u64,
        byte_len: (2 * ALLOCATION_GRANULARITY) as u64,
    }]));
    {
        let guard = ctx.virtual_memory.read().unwrap();
        let alloc = guard.allocations.get(&dest).unwrap();
        let keys: Vec<usize> = alloc.physical_runs.keys().copied().collect();
        assert_eq!(keys, vec![0, 3 * ALLOCATION_GRANULARITY]);
    }

    // Partial unmap of the backing pool (pages 1..3):
    // - `dest` keeps its own Arc<PhysicalSection> refs and remains intact
    // - unmapped backing hole fails `resolve_physical_runs`
    // - atomic batch with valid op 0 + unmapped backing op 1 leaves `dest` untouched
    assert_eq!(
        ctx.unmap_physical_range(backing + ALLOCATION_GRANULARITY, 2 * ALLOCATION_GRANULARITY),
        PhysicalMapTargetOutcome::Mapped
    );
    assert!(
        ctx.resolve_physical_runs(backing + ALLOCATION_GRANULARITY, ALLOCATION_GRANULARITY)
            .is_none()
    );
    assert!(
        ctx.resolve_physical_runs(backing, ALLOCATION_GRANULARITY)
            .is_some()
    );
    assert!(
        ctx.resolve_physical_runs(
            backing + 3 * ALLOCATION_GRANULARITY,
            3 * ALLOCATION_GRANULARITY
        )
        .is_some()
    );
    assert!(!ctx.apply_xbox_page_mappings(&[
        PhysicalPageMappingOp::Unmap {
            dest_va: dest as u64,
            byte_len: ALLOCATION_GRANULARITY as u64,
        },
        PhysicalPageMappingOp::Map {
            dest_va: (dest + ALLOCATION_GRANULARITY) as u64,
            backing_va: (backing + ALLOCATION_GRANULARITY) as u64,
            byte_len: ALLOCATION_GRANULARITY as u64,
        },
    ]));
    assert!(ctx.query_virtual_allocation(dest).unwrap().committed);
    assert!(
        ctx.query_virtual_allocation(dest + 2 * ALLOCATION_GRANULARITY)
            .unwrap()
            .committed
    );

    assert!(ctx.virtual_free(dest, 0, crate::kernel::MEM_RELEASE));
    assert!(ctx.virtual_free(backing, 0, crate::kernel::MEM_RELEASE));
    assert!(
        ctx.resolve_physical_runs(backing, ALLOCATION_GRANULARITY)
            .is_none()
    );
}

#[test]
fn apply_xbox_page_mappings_rejection_tracing_reason_codes_and_address_free() {
    let _lock = lock_trace_for_test();
    let _restore = TraceRestoreGuard {
        prev: hle_trace_stderr_enabled(),
    };
    clear_hle_trace();

    let ctx = test_kernel();
    let g = ALLOCATION_GRANULARITY;
    let g_u64 = g as u64;

    // Backing physical allocation: page 0 is mapped, page 1 stays unmapped.
    let backing = ctx.virtual_alloc_physical(0, 2 * g, 0);
    assert_ne!(backing, 0);
    let sec = Arc::new(PhysicalSection::allocate(g).unwrap());
    let run = PhysicalMapping {
        va_offset: 0,
        len: g,
        section: Arc::clone(&sec),
        section_offset: 0,
    };
    assert_eq!(
        ctx.map_physical_runs(backing, g, &[run]),
        PhysicalMapTargetOutcome::Mapped
    );

    let dest_phys = ctx.virtual_alloc_physical(0, 2 * g, 0);
    let dest_regular = ctx.virtual_alloc(0, g, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    let dest_placeholder = ctx.virtual_alloc_placeholder(0, g, 0);
    assert_ne!(dest_phys, 0);
    assert_ne!(dest_regular, 0);
    assert_ne!(dest_placeholder, 0);

    // Synthetic 64 KiB-aligned addresses guaranteed not to belong to any tracked allocation.
    let unmapped_dest: u64 = 0x0000_5A5A_CAFE_0000;
    let unmapped_backing: u64 = 0x0000_5B5B_BEEF_0000;
    assert!(
        ctx.query_virtual_allocation(unmapped_dest as usize)
            .is_none()
    );
    assert!(
        ctx.query_virtual_allocation(unmapped_backing as usize)
            .is_none()
    );

    let sensitive_addrs = [
        backing as u64,
        (backing + g) as u64,
        dest_phys as u64,
        dest_regular as u64,
        dest_placeholder as u64,
        unmapped_dest,
        unmapped_backing,
    ];

    // Disabled stderr tracing emits nothing and consumes no budget.
    set_hle_trace_stderr(false);
    assert!(!ctx.apply_xbox_page_mappings(&[PhysicalPageMappingOp::Map {
        dest_va: unmapped_dest,
        backing_va: backing as u64,
        byte_len: g_u64,
    }]));
    assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);
    assert!(recent_xbox_page_mapping_traces().is_empty());

    set_hle_trace_stderr(true);

    // 1. invalid_param (misaligned byte_len on map)
    clear_hle_trace();
    assert!(!ctx.apply_xbox_page_mappings(&[PhysicalPageMappingOp::Map {
        dest_va: dest_phys as u64,
        backing_va: backing as u64,
        byte_len: 4096,
    }]));
    assert_eq!(get_last_error(), ERROR_INVALID_PARAMETER);
    let entries = recent_xbox_page_mapping_traces();
    assert_eq!(entries.len(), 1);
    assert!(entries[0].contains(
        "apply_xbox_page_mappings rejected op_idx=0 op_count=1 kind=map byte_len=4096 reason=invalid_param"
    ));
    assert_line_has_no_hex_addr(&entries[0], &sensitive_addrs);

    // 2. invalid_param (zero dest_va on unmap)
    clear_hle_trace();
    assert!(
        !ctx.apply_xbox_page_mappings(&[PhysicalPageMappingOp::Unmap {
            dest_va: 0,
            byte_len: g_u64,
        }])
    );
    assert_eq!(get_last_error(), ERROR_INVALID_PARAMETER);
    let entries = recent_xbox_page_mapping_traces();
    assert_eq!(entries.len(), 1);
    assert!(entries[0].contains(&format!(
        "apply_xbox_page_mappings rejected op_idx=0 op_count=1 kind=unmap byte_len={g_u64} reason=invalid_param"
    )));

    // 3. invalid_param (checked_add overflow on map)
    clear_hle_trace();
    let overflow_va = (usize::MAX - g + 1) as u64;
    assert!(!ctx.apply_xbox_page_mappings(&[PhysicalPageMappingOp::Map {
        dest_va: overflow_va,
        backing_va: backing as u64,
        byte_len: g_u64,
    }]));
    assert_eq!(get_last_error(), ERROR_INVALID_PARAMETER);
    let entries = recent_xbox_page_mapping_traces();
    assert_eq!(entries.len(), 1);
    assert!(entries[0].contains(&format!(
        "apply_xbox_page_mappings rejected op_idx=0 op_count=1 kind=map byte_len={g_u64} reason=invalid_param"
    )));
    assert_line_has_no_hex_addr(&entries[0], &[overflow_va, backing as u64]);

    // 4. dest_not_found (op_idx=1 in a 2-op batch, verifying op_idx and op_count)
    clear_hle_trace();
    assert!(!ctx.apply_xbox_page_mappings(&[
        PhysicalPageMappingOp::Map {
            dest_va: dest_phys as u64,
            backing_va: backing as u64,
            byte_len: g_u64,
        },
        PhysicalPageMappingOp::Map {
            dest_va: unmapped_dest,
            backing_va: backing as u64,
            byte_len: g_u64,
        },
    ]));
    assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);
    let entries = recent_xbox_page_mapping_traces();
    assert_eq!(entries.len(), 1);
    assert!(entries[0].contains(&format!(
        "apply_xbox_page_mappings rejected op_idx=1 op_count=2 kind=map byte_len={g_u64} reason=dest_not_found"
    )));
    assert_line_has_no_hex_addr(&entries[0], &sensitive_addrs);

    // 5. dest_not_physical (map and unmap)
    clear_hle_trace();
    assert!(!ctx.apply_xbox_page_mappings(&[PhysicalPageMappingOp::Map {
        dest_va: dest_regular as u64,
        backing_va: backing as u64,
        byte_len: g_u64,
    }]));
    assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);
    assert!(
        !ctx.apply_xbox_page_mappings(&[PhysicalPageMappingOp::Unmap {
            dest_va: dest_regular as u64,
            byte_len: g_u64,
        }])
    );
    assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);
    let entries = recent_xbox_page_mapping_traces();
    assert_eq!(entries.len(), 2);
    assert!(entries[0].contains(&format!(
        "apply_xbox_page_mappings rejected op_idx=0 op_count=1 kind=map byte_len={g_u64} reason=dest_not_physical"
    )));
    assert!(entries[1].contains(&format!(
        "apply_xbox_page_mappings rejected op_idx=0 op_count=1 kind=unmap byte_len={g_u64} reason=dest_not_physical"
    )));
    for line in &entries {
        assert_line_has_no_hex_addr(line, &sensitive_addrs);
    }

    // 6. dest_is_placeholder (map and unmap)
    clear_hle_trace();
    assert!(!ctx.apply_xbox_page_mappings(&[PhysicalPageMappingOp::Map {
        dest_va: dest_placeholder as u64,
        backing_va: backing as u64,
        byte_len: g_u64,
    }]));
    assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);
    assert!(
        !ctx.apply_xbox_page_mappings(&[PhysicalPageMappingOp::Unmap {
            dest_va: dest_placeholder as u64,
            byte_len: g_u64,
        }])
    );
    assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);
    let entries = recent_xbox_page_mapping_traces();
    assert_eq!(entries.len(), 2);
    assert!(entries[0].contains(&format!(
        "apply_xbox_page_mappings rejected op_idx=0 op_count=1 kind=map byte_len={g_u64} reason=dest_is_placeholder"
    )));
    assert!(entries[1].contains(&format!(
        "apply_xbox_page_mappings rejected op_idx=0 op_count=1 kind=unmap byte_len={g_u64} reason=dest_is_placeholder"
    )));
    for line in &entries {
        assert_line_has_no_hex_addr(line, &sensitive_addrs);
    }

    // 7. backing_not_found
    clear_hle_trace();
    assert!(!ctx.apply_xbox_page_mappings(&[PhysicalPageMappingOp::Map {
        dest_va: dest_phys as u64,
        backing_va: unmapped_backing,
        byte_len: g_u64,
    }]));
    assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);
    let entries = recent_xbox_page_mapping_traces();
    assert_eq!(entries.len(), 1);
    assert!(entries[0].contains(&format!(
        "apply_xbox_page_mappings rejected op_idx=0 op_count=1 kind=map byte_len={g_u64} reason=backing_not_found"
    )));
    assert_line_has_no_hex_addr(&entries[0], &sensitive_addrs);

    // 8. backing_subrange_missing (page 1 of `backing` is unmapped)
    clear_hle_trace();
    assert!(!ctx.apply_xbox_page_mappings(&[PhysicalPageMappingOp::Map {
        dest_va: dest_phys as u64,
        backing_va: (backing + g) as u64,
        byte_len: g_u64,
    }]));
    assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);
    let entries = recent_xbox_page_mapping_traces();
    assert_eq!(entries.len(), 1);
    assert!(entries[0].contains(&format!(
        "apply_xbox_page_mappings rejected op_idx=0 op_count=1 kind=map byte_len={g_u64} reason=backing_subrange_missing"
    )));
    assert_line_has_no_hex_addr(&entries[0], &sensitive_addrs);

    // 9. overlapping_pin (map page 0 into dest_phys, pin it, reject map & unmap)
    assert!(ctx.apply_xbox_page_mappings(&[PhysicalPageMappingOp::Map {
        dest_va: dest_phys as u64,
        backing_va: backing as u64,
        byte_len: g_u64,
    }]));
    let pin = ctx
        .pin_virtual_range(dest_phys, g)
        .expect("mapped physical page should be pinnable");
    clear_hle_trace();
    assert!(!ctx.apply_xbox_page_mappings(&[PhysicalPageMappingOp::Map {
        dest_va: dest_phys as u64,
        backing_va: backing as u64,
        byte_len: g_u64,
    }]));
    assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);
    assert!(
        !ctx.apply_xbox_page_mappings(&[PhysicalPageMappingOp::Unmap {
            dest_va: dest_phys as u64,
            byte_len: g_u64,
        }])
    );
    assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);
    let entries = recent_xbox_page_mapping_traces();
    assert_eq!(entries.len(), 2);
    assert!(entries[0].contains(&format!(
        "apply_xbox_page_mappings rejected op_idx=0 op_count=1 kind=map byte_len={g_u64} reason=overlapping_pin"
    )));
    assert!(entries[1].contains(&format!(
        "apply_xbox_page_mappings rejected op_idx=0 op_count=1 kind=unmap byte_len={g_u64} reason=overlapping_pin"
    )));
    for line in &entries {
        assert_line_has_no_hex_addr(line, &sensitive_addrs);
    }
    drop(pin);

    // 10. reservation_missing (temporarily detach reservation entry, then restore cleanly)
    clear_hle_trace();
    let removed_res = ctx
        .virtual_memory
        .write()
        .unwrap()
        .reservations
        .remove(&dest_phys)
        .expect("dest_phys should have a host reservation");
    assert!(
        !ctx.apply_xbox_page_mappings(&[PhysicalPageMappingOp::Unmap {
            dest_va: dest_phys as u64,
            byte_len: g_u64,
        }])
    );
    assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);
    ctx.virtual_memory
        .write()
        .unwrap()
        .reservations
        .insert(dest_phys, removed_res);
    let entries = recent_xbox_page_mapping_traces();
    assert_eq!(entries.len(), 1);
    assert!(entries[0].contains(&format!(
        "apply_xbox_page_mappings rejected op_idx=0 op_count=1 kind=unmap byte_len={g_u64} reason=reservation_missing"
    )));
    assert_line_has_no_hex_addr(&entries[0], &sensitive_addrs);

    assert!(ctx.virtual_free(dest_phys, 0, MEM_RELEASE));
    assert!(ctx.virtual_free(dest_regular, 0, MEM_RELEASE));
    assert!(ctx.virtual_free(dest_placeholder, 0, MEM_RELEASE));
    assert!(ctx.virtual_free(backing, 0, MEM_RELEASE));
}

#[test]
fn apply_xbox_page_mappings_rejection_tracing_is_capped() {
    let _lock = lock_trace_for_test();
    let _restore = TraceRestoreGuard {
        prev: hle_trace_stderr_enabled(),
    };
    clear_hle_trace();

    let ctx = test_kernel();
    let op = PhysicalPageMappingOp::Unmap {
        dest_va: 0,
        byte_len: ALLOCATION_GRANULARITY as u64,
    };

    set_hle_trace_stderr(false);
    assert!(!ctx.apply_xbox_page_mappings(&[op]));
    assert!(recent_xbox_page_mapping_traces().is_empty());

    set_hle_trace_stderr(true);
    for _ in 0..(HLE_XBOX_PAGE_MAPPINGS_TRACE_LIMIT + 5) {
        assert!(!ctx.apply_xbox_page_mappings(&[op]));
    }
    assert_eq!(
        recent_xbox_page_mapping_traces().len(),
        HLE_XBOX_PAGE_MAPPINGS_TRACE_LIMIT
    );

    // clear_hle_trace resets the XboxPageMappings cap.
    clear_hle_trace();
    assert!(!ctx.apply_xbox_page_mappings(&[op]));
    assert_eq!(recent_xbox_page_mapping_traces().len(), 1);
}

#[test]
fn backing_alias_map_unmap_partial_remap_coalesce_chain_and_teardown() {
    use super::BackingAlias;
    use crate::kernel::MEM_DECOMMIT;

    let ctx = test_kernel();
    let g = ALLOCATION_GRANULARITY;
    let g64 = g as u64;
    let pages = 6usize;
    let total = pages * g;

    let backing = ctx.virtual_alloc_physical(0, total, 0);
    let dest = ctx.virtual_alloc_physical(0, total, 0);
    let dest2 = ctx.virtual_alloc_physical(0, 2 * g, 0);
    assert!(backing != 0 && dest != 0 && dest2 != 0);

    let sec = Arc::new(PhysicalSection::allocate(total).unwrap());
    let init_run = PhysicalMapping {
        va_offset: 0,
        len: total,
        section: Arc::clone(&sec),
        section_offset: 0,
    };
    assert_eq!(
        ctx.map_physical_runs(backing, total, &[init_run]),
        PhysicalMapTargetOutcome::Mapped
    );

    // Unaliased queries return NotAliased (including static MEM_PHYSICAL backing pool).
    assert_eq!(ctx.resolve_backing_alias(0, 256), BackingAlias::NotAliased);
    assert_eq!(
        ctx.resolve_backing_alias(dest as u64, 0),
        BackingAlias::NotAliased
    );
    assert_eq!(
        ctx.resolve_backing_alias(backing as u64, 256),
        BackingAlias::NotAliased
    );
    assert_eq!(
        ctx.resolve_backing_alias(dest as u64, 256),
        BackingAlias::NotAliased
    );

    // 1. Map dest[0..4) -> backing[0..4) in two separate contiguous calls -> coalesces into
    //    a single contiguous interval covering straddling spans.
    assert!(ctx.apply_xbox_page_mappings(&[PhysicalPageMappingOp::Map {
        dest_va: dest as u64,
        backing_va: backing as u64,
        byte_len: 2 * g64,
    }]));
    assert!(ctx.apply_xbox_page_mappings(&[PhysicalPageMappingOp::Map {
        dest_va: dest as u64 + 2 * g64,
        backing_va: backing as u64 + 2 * g64,
        byte_len: 2 * g64,
    }]));
    {
        let guard = ctx.virtual_memory.read().unwrap();
        assert_eq!(guard.page_mapping_aliases.entries.len(), 1);
    }
    assert_eq!(
        ctx.resolve_backing_alias(dest as u64 + 2 * g64 - 0x100, 0x200),
        BackingAlias::ContiguousBacking {
            backing_va: backing as u64 + 2 * g64 - 0x100,
        }
    );
    // Span extending past mapped [0..4) into unmapped page 4 -> NonContiguousOrUnmapped.
    assert_eq!(
        ctx.resolve_backing_alias(dest as u64 + 4 * g64 - 0x100, 0x200),
        BackingAlias::NonContiguousOrUnmapped
    );
    // Unmapped page 4 wholly outside alias -> NotAliased.
    assert_eq!(
        ctx.resolve_backing_alias(dest as u64 + 4 * g64, 0x100),
        BackingAlias::NotAliased
    );

    // 2. Partial remap of interior page 1 -> backing[5] splits into 3 intervals:
    //    page 1 resolves to backing[5], straddling boundaries return NonContiguousOrUnmapped.
    assert!(ctx.apply_xbox_page_mappings(&[PhysicalPageMappingOp::Map {
        dest_va: dest as u64 + g64,
        backing_va: backing as u64 + 5 * g64,
        byte_len: g64,
    }]));
    {
        let guard = ctx.virtual_memory.read().unwrap();
        assert_eq!(guard.page_mapping_aliases.entries.len(), 3);
    }
    assert_eq!(
        ctx.resolve_backing_alias(dest as u64 + g64 + 0x123, 0x40),
        BackingAlias::ContiguousBacking {
            backing_va: backing as u64 + 5 * g64 + 0x123,
        }
    );
    assert_eq!(
        ctx.resolve_backing_alias(dest as u64 + g64 - 0x10, 0x20),
        BackingAlias::NonContiguousOrUnmapped
    );
    assert_eq!(
        ctx.resolve_backing_alias(dest as u64 + 2 * g64 - 0x10, 0x20),
        BackingAlias::NonContiguousOrUnmapped
    );

    // Remapping page 1 back to backing[1] coalesces left+right back into 1 interval.
    assert!(ctx.apply_xbox_page_mappings(&[PhysicalPageMappingOp::Map {
        dest_va: dest as u64 + g64,
        backing_va: backing as u64 + g64,
        byte_len: g64,
    }]));
    {
        let guard = ctx.virtual_memory.read().unwrap();
        assert_eq!(guard.page_mapping_aliases.entries.len(), 1);
    }
    assert_eq!(
        ctx.resolve_backing_alias(dest as u64 + g64 - 0x10, 0x20),
        BackingAlias::ContiguousBacking {
            backing_va: backing as u64 + g64 - 0x10,
        }
    );

    // 3. Chained alias rejection: dest2[0..1) -> dest[0..1) -> backing[0..1).
    //    dest[0] still resolves to backing[0], while dest2[0] is rejected as
    //    NonContiguousOrUnmapped because its backing (`dest`) is itself an alias destination.
    assert!(ctx.apply_xbox_page_mappings(&[PhysicalPageMappingOp::Map {
        dest_va: dest2 as u64,
        backing_va: dest as u64,
        byte_len: g64,
    }]));
    assert_eq!(
        ctx.resolve_backing_alias(dest as u64 + 0x40, 0x80),
        BackingAlias::ContiguousBacking {
            backing_va: backing as u64 + 0x40,
        }
    );
    assert_eq!(
        ctx.resolve_backing_alias(dest2 as u64 + 0x40, 0x80),
        BackingAlias::NonContiguousOrUnmapped
    );

    // 4. Failed multi-op validation leaves alias table completely untouched.
    assert!(!ctx.apply_xbox_page_mappings(&[
        PhysicalPageMappingOp::Unmap {
            dest_va: dest as u64,
            byte_len: g64,
        },
        PhysicalPageMappingOp::Map {
            dest_va: dest as u64 + g64,
            backing_va: 0, // invalid -> fails validation phase
            byte_len: g64,
        },
    ]));
    assert_eq!(
        ctx.resolve_backing_alias(dest as u64 + 0x40, 0x80),
        BackingAlias::ContiguousBacking {
            backing_va: backing as u64 + 0x40,
        }
    );

    // 5. Unmapping dest[0..1) drops both dest[0] (dest side) and dest2[0] (backing side).
    assert!(
        ctx.apply_xbox_page_mappings(&[PhysicalPageMappingOp::Unmap {
            dest_va: dest as u64,
            byte_len: g64,
        }])
    );
    assert_eq!(
        ctx.resolve_backing_alias(dest as u64 + 0x40, 0x80),
        BackingAlias::NotAliased
    );
    assert_eq!(
        ctx.resolve_backing_alias(dest2 as u64 + 0x40, 0x80),
        BackingAlias::NotAliased
    );
    // dest[1..4) survived intact.
    assert_eq!(
        ctx.resolve_backing_alias(dest as u64 + g64 + 0x40, 0x80),
        BackingAlias::ContiguousBacking {
            backing_va: backing as u64 + g64 + 0x40,
        }
    );

    // 6. Backing-side unmap (`XMemUnmapPhysicalPages` -> `unmap_physical_range`) splits
    //    dest[1..4) by dropping backing[2], leaving dest[1] and dest[3] intact.
    assert_eq!(
        ctx.unmap_physical_range(backing + 2 * g, g),
        PhysicalMapTargetOutcome::Mapped
    );
    assert_eq!(
        ctx.resolve_backing_alias(dest as u64 + g64 + 0x40, 0x80),
        BackingAlias::ContiguousBacking {
            backing_va: backing as u64 + g64 + 0x40,
        }
    );
    assert_eq!(
        ctx.resolve_backing_alias(dest as u64 + 2 * g64 + 0x40, 0x80),
        BackingAlias::NotAliased
    );
    assert_eq!(
        ctx.resolve_backing_alias(dest as u64 + 3 * g64 + 0x40, 0x80),
        BackingAlias::ContiguousBacking {
            backing_va: backing as u64 + 3 * g64 + 0x40,
        }
    );

    // 7. Backing-side overwrite via `map_physical_runs` clears aliases for the overwritten
    //    backing page (`backing[1]`), while leaving `dest[3]` intact.
    let sec2 = Arc::new(PhysicalSection::allocate(g).unwrap());
    assert_eq!(
        ctx.map_physical_runs(
            backing + g,
            g,
            &[PhysicalMapping {
                va_offset: 0,
                len: g,
                section: sec2,
                section_offset: 0,
            }],
        ),
        PhysicalMapTargetOutcome::Mapped
    );
    assert_eq!(
        ctx.resolve_backing_alias(dest as u64 + g64 + 0x40, 0x80),
        BackingAlias::NotAliased
    );
    assert_eq!(
        ctx.resolve_backing_alias(dest as u64 + 3 * g64 + 0x40, 0x80),
        BackingAlias::ContiguousBacking {
            backing_va: backing as u64 + 3 * g64 + 0x40,
        }
    );

    // 8. `VirtualFree(MEM_RELEASE)` on the backing pool clears all remaining aliases whose
    //    backing resided inside that freed reservation so a later allocation reusing the same
    //    VA cannot silently re-alias stale destinations.
    assert!(ctx.virtual_free(backing, 0, MEM_RELEASE));
    assert_eq!(
        ctx.resolve_backing_alias(dest as u64 + 3 * g64 + 0x40, 0x80),
        BackingAlias::NotAliased
    );

    // 9. `VirtualFree(MEM_DECOMMIT)` clears aliases covering the decommitted range.
    let backing2 = ctx.virtual_alloc_physical(0, g, 0);
    let dest3 = ctx.virtual_alloc_physical(0, g, 0);
    let sec3 = Arc::new(PhysicalSection::allocate(g).unwrap());
    assert_eq!(
        ctx.map_physical_runs(
            backing2,
            g,
            &[PhysicalMapping {
                va_offset: 0,
                len: g,
                section: sec3,
                section_offset: 0,
            }],
        ),
        PhysicalMapTargetOutcome::Mapped
    );
    assert!(ctx.apply_xbox_page_mappings(&[PhysicalPageMappingOp::Map {
        dest_va: dest3 as u64,
        backing_va: backing2 as u64,
        byte_len: g64,
    }]));
    assert_eq!(
        ctx.resolve_backing_alias(dest3 as u64, 0x100),
        BackingAlias::ContiguousBacking {
            backing_va: backing2 as u64,
        }
    );
    assert!(ctx.virtual_free(backing2, g, MEM_DECOMMIT));
    assert_eq!(
        ctx.resolve_backing_alias(dest3 as u64, 0x100),
        BackingAlias::NotAliased
    );

    assert!(ctx.virtual_free(dest, 0, MEM_RELEASE));
    assert!(ctx.virtual_free(dest2, 0, MEM_RELEASE));
    assert!(ctx.virtual_free(dest3, 0, MEM_RELEASE));
    assert!(ctx.virtual_free(backing2, 0, MEM_RELEASE));
}

#[test]
fn backing_alias_concurrent_query_vs_remap_never_observes_torn_state() {
    use super::BackingAlias;
    use std::sync::atomic::{AtomicBool, Ordering};

    let ctx = test_kernel();
    let g = ALLOCATION_GRANULARITY;
    let g64 = g as u64;
    let backing = ctx.virtual_alloc_physical(0, 4 * g, 0);
    let dest = ctx.virtual_alloc_physical(0, 2 * g, 0);
    assert!(backing != 0 && dest != 0);

    let sec = Arc::new(PhysicalSection::allocate(4 * g).unwrap());
    assert_eq!(
        ctx.map_physical_runs(
            backing,
            4 * g,
            &[PhysicalMapping {
                va_offset: 0,
                len: 4 * g,
                section: sec,
                section_offset: 0,
            }],
        ),
        PhysicalMapTargetOutcome::Mapped
    );
    assert!(ctx.apply_xbox_page_mappings(&[PhysicalPageMappingOp::Map {
        dest_va: dest as u64,
        backing_va: backing as u64,
        byte_len: 2 * g64,
    }]));

    let done = Arc::new(AtomicBool::new(false));
    let reader_ctx = Arc::clone(&ctx);
    let reader_done = Arc::clone(&done);
    let b0 = backing as u64;
    let b2 = backing as u64 + 2 * g64;
    let d0 = dest as u64;

    let reader = std::thread::spawn(move || {
        let mut iters = 0usize;
        while !reader_done.load(Ordering::Acquire) || iters < 64 {
            let res = reader_ctx.resolve_backing_alias(d0 + 0x100, 2 * g64 - 0x200);
            // Every atomic batch maps all 2 pages contiguously to either b0 or b2 (or
            // unmaps both together), so a torn half-remapped NonContiguousOrUnmapped state
            // must never be observed.
            let ok = match res {
                BackingAlias::NotAliased => true,
                BackingAlias::ContiguousBacking { backing_va } => {
                    backing_va == b0 + 0x100 || backing_va == b2 + 0x100
                }
                BackingAlias::NonContiguousOrUnmapped => false,
            };
            assert!(
                ok,
                "unexpected alias resolution during concurrent atomic remap: {res:?}"
            );
            iters += 1;
        }
    });

    for i in 0..80 {
        let target_backing = if i % 2 == 0 { b2 } else { b0 };
        assert!(ctx.apply_xbox_page_mappings(&[PhysicalPageMappingOp::Map {
            dest_va: d0,
            backing_va: target_backing,
            byte_len: 2 * g64,
        }]));
        if i % 7 == 0 {
            assert!(
                ctx.apply_xbox_page_mappings(&[PhysicalPageMappingOp::Unmap {
                    dest_va: d0,
                    byte_len: 2 * g64,
                }])
            );
        }
    }
    done.store(true, Ordering::Release);
    reader.join().unwrap();

    assert!(ctx.virtual_free(dest, 0, MEM_RELEASE));
    assert!(ctx.virtual_free(backing, 0, MEM_RELEASE));
}
