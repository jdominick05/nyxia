use std::time::{Duration, Instant};

use nyxia_os::{ALLOCATION_GRANULARITY, VirtualRegion};

use super::memory::*;

use super::*;
use nyxia_os::{default_clock, default_memory};
use nyxia_vfs::LooseDirVfs;
use std::path::PathBuf;

struct TempDir(PathBuf);

impl TempDir {
    fn new(label: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(1);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("nyxia-vm-runs-{label}-{}-{id}", std::process::id()));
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

fn make_synthetic_alloc(base: usize, page_count: usize, page_size: usize) -> GuestAllocation {
    let size = page_count * page_size;
    GuestAllocation::placeholder(
        VirtualRegion::from_raw(base, size, false),
        base,
        page_size,
        0,
    )
}

fn assert_run_invariants(alloc: &GuestAllocation) {
    if alloc.page_count == 0 {
        assert!(
            alloc.runs.is_empty(),
            "zero-page allocation must have empty runs"
        );
        return;
    }
    assert!(
        alloc.runs.contains_key(&0),
        "non-empty allocation must have key 0"
    );
    let mut prev: Option<(usize, PageState)> = None;
    for (&start, &state) in &alloc.runs {
        assert!(
            start < alloc.page_count,
            "run start {start} must be < page_count {}",
            alloc.page_count
        );
        if let Some((prev_start, prev_state)) = prev {
            assert!(prev_start < start);
            assert_ne!(
                prev_state, state,
                "adjacent runs at {prev_start} and {start} must be coalesced"
            );
        }
        prev = Some((start, state));
    }
}

#[test]
fn empty_allocation_invariants() {
    let mut alloc = make_synthetic_alloc(0x1000_0000, 0, 4096);
    assert_run_invariants(&alloc);
    assert!(!alloc.has_committed_pages());
    assert!(alloc.is_range_committed_and_readable(0..0));
    alloc.set_range_state(
        0..0,
        PageState {
            committed: true,
            protection: PAGE_READWRITE,
        },
    );
    assert_eq!(
        alloc.set_range_protection(0..0, PAGE_READONLY),
        PAGE_NOACCESS
    );
    alloc.reset_uncommitted();
    assert_run_invariants(&alloc);
}

#[test]
fn split_merge_and_coalesce_state_and_protection() {
    let rw = PageState {
        committed: true,
        protection: PAGE_READWRITE,
    };
    let ro = PageState {
        committed: true,
        protection: PAGE_READONLY,
    };
    let mut alloc = make_synthetic_alloc(0x2000_0000, 16, 4096);
    assert_run_invariants(&alloc);
    assert_eq!(alloc.runs.len(), 1);
    assert_eq!(alloc.run_at(0), (0, 16, PageState::UNCOMMITTED));
    assert_eq!(alloc.run_at(15), (0, 16, PageState::UNCOMMITTED));
    assert!(!alloc.has_committed_pages());

    // Partial commit in the middle splits into 3 runs.
    alloc.set_range_state(4..8, rw);
    assert_run_invariants(&alloc);
    assert_eq!(alloc.runs.len(), 3);
    assert_eq!(alloc.run_at(3), (0, 4, PageState::UNCOMMITTED));
    assert_eq!(alloc.run_at(5), (4, 8, rw));
    assert_eq!(alloc.run_at(8), (8, 16, PageState::UNCOMMITTED));
    assert!(alloc.has_committed_pages());

    // No-op commit inside an identical run keeps run count unchanged.
    alloc.set_range_state(5..7, rw);
    assert_run_invariants(&alloc);
    assert_eq!(alloc.runs.len(), 3);

    // Adjacent commit extends and coalesces on both sides.
    alloc.set_range_state(2..4, rw);
    alloc.set_range_state(8..10, rw);
    assert_run_invariants(&alloc);
    assert_eq!(alloc.runs.len(), 3);
    assert_eq!(alloc.run_at(2), (2, 10, rw));

    // Partial protect splits inside the committed run.
    assert_eq!(
        alloc.set_range_protection(4..6, PAGE_READONLY),
        PAGE_READWRITE
    );
    assert_run_invariants(&alloc);
    assert_eq!(alloc.runs.len(), 5);
    assert_eq!(alloc.run_at(3), (2, 4, rw));
    assert_eq!(alloc.run_at(4), (4, 6, ro));
    assert_eq!(alloc.run_at(6), (6, 10, rw));

    // Protect across mixed uncommitted + committed + uncommitted preserves committed flags
    // and coalesces the internal committed runs (2..4 RW, 4..6 RO, 6..10 RW -> 2..10 RO).
    assert_eq!(
        alloc.set_range_protection(1..12, PAGE_READONLY),
        PAGE_NOACCESS
    );
    assert_run_invariants(&alloc);
    let uncomm_ro = PageState {
        committed: false,
        protection: PAGE_READONLY,
    };
    assert_eq!(alloc.run_at(0), (0, 1, PageState::UNCOMMITTED));
    assert_eq!(alloc.run_at(1), (1, 2, uncomm_ro));
    assert_eq!(alloc.run_at(2), (2, 10, ro));
    assert_eq!(alloc.run_at(10), (10, 12, uncomm_ro));
    assert_eq!(alloc.run_at(12), (12, 16, PageState::UNCOMMITTED));

    // Protecting uncommitted sub-ranges back to NOACCESS coalesces with outer runs.
    assert_eq!(
        alloc.set_range_protection(0..2, PAGE_NOACCESS),
        PAGE_NOACCESS
    );
    assert_eq!(
        alloc.set_range_protection(10..16, PAGE_NOACCESS),
        PAGE_READONLY
    );
    assert_run_invariants(&alloc);
    assert_eq!(alloc.runs.len(), 3);
    assert_eq!(alloc.run_at(0), (0, 2, PageState::UNCOMMITTED));
    assert_eq!(alloc.run_at(5), (2, 10, ro));
    assert_eq!(alloc.run_at(10), (10, 16, PageState::UNCOMMITTED));

    // Partial decommit splits committed run; full decommit coalesces back to 1 run.
    alloc.set_range_state(4..6, PageState::UNCOMMITTED);
    assert_run_invariants(&alloc);
    assert_eq!(alloc.runs.len(), 5);
    alloc.set_range_state(2..10, PageState::UNCOMMITTED);
    assert_run_invariants(&alloc);
    assert_eq!(alloc.runs.len(), 1);
    assert!(!alloc.has_committed_pages());
}

#[test]
fn differential_model_matches_run_map() {
    let page_count = 64;
    let mut alloc = make_synthetic_alloc(0x3000_0000, page_count, 4096);
    let mut model = vec![PageState::UNCOMMITTED; page_count];
    let prots = [
        PAGE_NOACCESS,
        PAGE_READONLY,
        PAGE_READWRITE,
        PAGE_EXECUTE,
        PAGE_EXECUTE_READ,
        PAGE_READWRITE | PAGE_GUARD,
    ];

    // Deterministic LCG for reproducible differential testing.
    let mut seed: u64 = 0x51A7_C0DE_1234_5678;
    let mut next_u64 = || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        seed
    };

    for step in 0..500 {
        let a = (next_u64() as usize) % page_count;
        let b = (next_u64() as usize) % page_count;
        let (start, end) = if a <= b { (a, b + 1) } else { (b, a + 1) };
        let prot = prots[(next_u64() as usize) % prots.len()];

        if step % 3 == 0 {
            let committed = (next_u64() & 1) != 0;
            let state = PageState {
                committed,
                protection: prot,
            };
            alloc.set_range_state(start..end, state);
            model[start..end].fill(state);
        } else if step % 3 == 1 {
            let got_old = alloc.set_range_protection(start..end, prot);
            let expected_old = model[start].protection;
            assert_eq!(got_old, expected_old, "step {step} old protection mismatch");
            for slot in &mut model[start..end] {
                slot.protection = prot;
            }
        } else {
            alloc.reset_uncommitted();
            model.fill(PageState::UNCOMMITTED);
        }

        assert_run_invariants(&alloc);
        assert_eq!(
            alloc.has_committed_pages(),
            model.iter().any(|s| s.committed),
            "step {step} has_committed_pages mismatch"
        );

        for idx in 0..page_count {
            let expected = model[idx];
            let mut exp_start = idx;
            while exp_start > 0 && model[exp_start - 1] == expected {
                exp_start -= 1;
            }
            let mut exp_end = idx + 1;
            while exp_end < page_count && model[exp_end] == expected {
                exp_end += 1;
            }
            assert_eq!(
                alloc.run_at(idx),
                (exp_start, exp_end, expected),
                "step {step} run_at({idx}) mismatch"
            );
        }

        let qa = (next_u64() as usize) % page_count;
        let qb = (next_u64() as usize) % page_count;
        let (qs, qe) = if qa <= qb { (qa, qb + 1) } else { (qb, qa + 1) };
        let exp_readable = model[qs..qe]
            .iter()
            .all(|s| s.committed && is_readable_win32_protection(s.protection));
        assert_eq!(
            alloc.is_range_committed_and_readable(qs..qe),
            exp_readable,
            "step {step} is_range_committed_and_readable({qs}..{qe}) mismatch"
        );
    }
}

#[test]
fn kernel_multi_run_query_protect_pin_and_placeholder_lifecycle() {
    let temp = TempDir::new("kernel-vm-lifecycle");
    let vfs = Arc::new(LooseDirVfs::open(&temp.0).unwrap());
    let kernel = KernelContext::new(vfs, default_memory().into(), default_clock().into());
    let page = default_memory().page_size();
    let alloc_size = ALLOCATION_GRANULARITY * 2;
    let pages_total = alloc_size / page;

    // Reserve without commit -> single uncommitted run.
    let base = kernel.virtual_alloc(0, alloc_size, MEM_RESERVE, PAGE_NOACCESS);
    assert_ne!(base, 0);
    assert_eq!(
        kernel.query_virtual_region(base),
        Some((base, base, alloc_size, false, PAGE_NOACCESS))
    );
    assert_eq!(
        kernel.query_virtual_allocation(base + page),
        Some(VirtualAllocationInfo {
            allocation_base: base,
            allocation_size: alloc_size,
            region_base: base,
            region_size: alloc_size,
            committed: false,
            protection: PAGE_NOACCESS,
            is_physical: false,
            is_gpu_coherent: false,
            origin: crate::kernel::VirtualAllocationOrigin::VirtualAlloc,
        })
    );
    assert!(kernel.query_virtual_allocation(base + alloc_size).is_none());

    // Commit pages [2..5) RW and [5..8) RO.
    assert_eq!(
        kernel.virtual_alloc(base + 2 * page, 3 * page, MEM_COMMIT, PAGE_READWRITE),
        base + 2 * page
    );
    assert_eq!(
        kernel.virtual_alloc(base + 5 * page, 3 * page, MEM_COMMIT, PAGE_READONLY),
        base + 5 * page
    );

    assert_eq!(
        kernel.query_virtual_region(base),
        Some((base, base, 2 * page, false, PAGE_NOACCESS))
    );
    assert_eq!(
        kernel.query_virtual_region(base + 4 * page),
        Some((base + 2 * page, base, 3 * page, true, PAGE_READWRITE))
    );
    assert_eq!(
        kernel.query_virtual_region(base + 5 * page),
        Some((base + 5 * page, base, 3 * page, true, PAGE_READONLY))
    );
    assert_eq!(
        kernel.query_virtual_region(base + 8 * page),
        Some((
            base + 8 * page,
            base,
            (pages_total - 8) * page,
            false,
            PAGE_NOACCESS
        ))
    );

    // Pin spanning two adjacent committed readable runs (RW + RO) succeeds.
    let pin = kernel
        .pin_virtual_range(base + 3 * page, 4 * page)
        .expect("pin across adjacent RW and RO committed runs");
    assert!(!kernel.virtual_free(base + 4 * page, 2 * page, MEM_DECOMMIT));
    assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);
    assert!(
        kernel
            .virtual_protect(base + 4 * page, 2 * page, PAGE_NOACCESS)
            .is_err()
    );
    drop(pin);

    // Pin overlapping uncommitted page fails.
    assert!(kernel.pin_virtual_range(base + page, 3 * page).is_none());

    // VirtualProtect splits inside a committed run [2..5) RW -> [2..3) RW, [3..4) RO, [4..5) RW.
    let old_mid = kernel
        .virtual_protect(base + 3 * page, page, PAGE_READONLY)
        .expect("split committed RW run with RO page");
    assert_eq!(old_mid, PAGE_READWRITE);
    assert_eq!(
        kernel.query_virtual_region(base + 2 * page),
        Some((base + 2 * page, base, page, true, PAGE_READWRITE))
    );
    assert_eq!(
        kernel.query_virtual_region(base + 3 * page),
        Some((base + 3 * page, base, page, true, PAGE_READONLY))
    );
    assert_eq!(
        kernel.query_virtual_region(base + 4 * page),
        Some((base + 4 * page, base, page, true, PAGE_READWRITE))
    );

    // VirtualProtect across committed [2..5) (RW, RO, RW) + [5..7) RO returns the old
    // protection at the start page and coalesces the committed runs into [2..8) RO.
    let old = kernel
        .virtual_protect(base + 2 * page, 5 * page, PAGE_READONLY)
        .expect("protect adjacent committed runs");
    assert_eq!(old, PAGE_READWRITE);
    assert_eq!(
        kernel.query_virtual_allocation(base + 2 * page),
        Some(VirtualAllocationInfo {
            allocation_base: base,
            allocation_size: alloc_size,
            region_base: base + 2 * page,
            region_size: 6 * page,
            committed: true,
            protection: PAGE_READONLY,
            is_physical: false,
            is_gpu_coherent: false,
            origin: crate::kernel::VirtualAllocationOrigin::VirtualAlloc,
        })
    );

    // Execute-only and guard pages are not CPU-readable for pinning.
    assert!(
        kernel
            .virtual_protect(base + 2 * page, page, PAGE_EXECUTE)
            .is_ok()
    );
    assert!(kernel.pin_virtual_range(base + 2 * page, page).is_none());
    assert!(
        kernel
            .virtual_protect(base + 3 * page, page, PAGE_READONLY | PAGE_GUARD)
            .is_ok()
    );
    assert!(kernel.pin_virtual_range(base + 3 * page, page).is_none());

    // Decommit middle and verify full coalescing back into a single uncommitted run.
    assert!(kernel.virtual_free(base + 2 * page, 6 * page, MEM_DECOMMIT));
    assert_eq!(
        kernel.query_virtual_region(base + 4 * page),
        Some((base, base, alloc_size, false, PAGE_NOACCESS))
    );
    assert!(kernel.virtual_free(base, 0, MEM_RELEASE));

    // Placeholder split -> replace -> pin denied on placeholder -> revert -> coalesce -> release.
    let ph = kernel.virtual_alloc_placeholder(0, alloc_size, 0);
    assert_ne!(ph, 0);
    assert!(kernel.virtual_free(
        ph,
        ALLOCATION_GRANULARITY,
        MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER
    ));
    let ph_upper = ph + ALLOCATION_GRANULARITY;
    assert_eq!(
        kernel.virtual_replace_placeholder(
            ph,
            ALLOCATION_GRANULARITY,
            MEM_COMMIT,
            PAGE_READWRITE,
            0
        ),
        ph
    );
    assert_eq!(
        kernel.query_virtual_region(ph),
        Some((ph, ph, ALLOCATION_GRANULARITY, true, PAGE_READWRITE))
    );
    assert_eq!(
        kernel.query_virtual_region(ph_upper),
        Some((
            ph_upper,
            ph_upper,
            ALLOCATION_GRANULARITY,
            false,
            PAGE_NOACCESS
        ))
    );
    assert!(
        kernel
            .pin_virtual_range(ph, ALLOCATION_GRANULARITY)
            .is_some()
    );
    assert!(
        kernel
            .pin_virtual_range(ph_upper, ALLOCATION_GRANULARITY)
            .is_none()
    );

    // Replace upper placeholder as well and verify pinning across adjacent allocations.
    assert_eq!(
        kernel.virtual_replace_placeholder(
            ph_upper,
            ALLOCATION_GRANULARITY,
            MEM_COMMIT,
            PAGE_READONLY,
            0
        ),
        ph_upper
    );
    let cross_pin = kernel
        .pin_virtual_range(ph_upper - page, 2 * page)
        .expect("pin across adjacent committed allocations");
    assert!(!kernel.virtual_free(ph_upper, 0, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER));
    assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);
    drop(cross_pin);

    // Revert both committed replacements back to placeholders.
    assert!(kernel.virtual_free(ph_upper, 0, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER));
    assert!(kernel.virtual_free(ph, 0, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER));
    assert_eq!(
        kernel.query_virtual_region(ph),
        Some((ph, ph, ALLOCATION_GRANULARITY, false, PAGE_NOACCESS))
    );
    assert!(
        kernel
            .pin_virtual_range(ph, ALLOCATION_GRANULARITY)
            .is_none()
    );

    // Coalesce split placeholders back into a single allocation.
    assert!(kernel.virtual_free(ph, alloc_size, MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS));
    assert_eq!(
        kernel.query_virtual_allocation(ph + ALLOCATION_GRANULARITY),
        Some(VirtualAllocationInfo {
            allocation_base: ph,
            allocation_size: alloc_size,
            region_base: ph,
            region_size: alloc_size,
            committed: false,
            protection: PAGE_NOACCESS,
            is_physical: false,
            is_gpu_coherent: false,
            origin: crate::kernel::VirtualAllocationOrigin::XMemVirtualAlloc,
        })
    );
    assert!(kernel.virtual_free(ph, 0, MEM_RELEASE));
}

#[test]
fn multi_million_page_reservation_queries_are_logarithmic() {
    // 4,194,304 x 4 KiB pages = 16 GiB virtual reservation.
    let page_count = 4 * 1024 * 1024;
    let page_size = 4096;
    let mut alloc = make_synthetic_alloc(0x1_0000_0000, page_count, page_size);
    let rw = PageState {
        committed: true,
        protection: PAGE_READWRITE,
    };
    let ro = PageState {
        committed: true,
        protection: PAGE_READONLY,
    };

    alloc.set_range_state(1_000_000..1_001_024, rw);
    alloc.set_range_state(2_500_000..2_504_096, ro);
    alloc.set_range_state(4_000_000..4_000_512, rw);
    assert_run_invariants(&alloc);
    assert_eq!(alloc.runs.len(), 7);

    let queries = 100_000usize;
    let start = Instant::now();
    for i in 0..queries {
        let page_idx = (i * 2654435761usize) % page_count;
        let (s, e, st) = alloc.run_at(page_idx);
        assert!(s <= page_idx && page_idx < e);
        if (1_000_000..1_001_024).contains(&page_idx) {
            assert_eq!((s, e, st), (1_000_000, 1_001_024, rw));
        } else if (2_500_000..2_504_096).contains(&page_idx) {
            assert_eq!((s, e, st), (2_500_000, 2_504_096, ro));
        } else if (4_000_000..4_000_512).contains(&page_idx) {
            assert_eq!((s, e, st), (4_000_000, 4_000_512, rw));
        } else {
            assert!(!st.committed);
        }
    }
    let elapsed = start.elapsed();
    assert!(
        elapsed < Duration::from_secs(2),
        "{queries} run_at queries over {page_count} pages took {elapsed:?}"
    );
}

#[test]
fn query_virtual_allocation_distinguishes_mem_physical_from_ordinary_allocs() {
    let temp = TempDir::new("kernel-vm-is-physical");
    let vfs = Arc::new(LooseDirVfs::open(&temp.0).unwrap());
    let kernel = KernelContext::new(vfs, default_memory().into(), default_clock().into());
    let alloc_size = ALLOCATION_GRANULARITY * 2;

    // Ordinary VirtualAlloc reports `is_physical == false`.
    let regular = kernel.virtual_alloc(0, alloc_size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    assert_ne!(regular, 0);
    let reg_info = kernel
        .query_virtual_allocation(regular)
        .expect("regular allocation tracked");
    assert!(!reg_info.is_physical);
    assert!(reg_info.committed);
    assert!(kernel.virtual_free(regular, 0, MEM_RELEASE));

    // Direct `virtual_alloc_physical` (`MEM_PHYSICAL`) reports `is_physical == true`.
    let phys = kernel.virtual_alloc_physical(0, alloc_size, MEM_PHYSICAL as u64);
    assert_ne!(phys, 0);
    let phys_info = kernel
        .query_virtual_allocation(phys)
        .expect("physical allocation tracked");
    assert!(phys_info.is_physical);
    assert!(!phys_info.committed);
    assert!(kernel.virtual_free(phys, 0, MEM_RELEASE));

    // Placeholder split: physical replacement reports `is_physical == true`, committed ordinary
    // replacement reports `is_physical == false`, and reverting to placeholder resets to `false`.
    let ph = kernel.virtual_alloc_placeholder(0, alloc_size, 0);
    assert_ne!(ph, 0);
    assert!(
        !kernel
            .query_virtual_allocation(ph)
            .expect("placeholder tracked")
            .is_physical
    );
    assert!(kernel.virtual_free(
        ph,
        ALLOCATION_GRANULARITY,
        MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER
    ));
    let ph_upper = ph + ALLOCATION_GRANULARITY;
    assert_eq!(
        kernel.virtual_replace_placeholder(
            ph,
            ALLOCATION_GRANULARITY,
            MEM_RESERVE | MEM_PHYSICAL,
            PAGE_NOACCESS,
            MEM_PHYSICAL as u64,
        ),
        ph
    );
    assert_eq!(
        kernel.virtual_replace_placeholder(
            ph_upper,
            ALLOCATION_GRANULARITY,
            MEM_COMMIT,
            PAGE_READWRITE,
            0,
        ),
        ph_upper
    );
    assert!(
        kernel
            .query_virtual_allocation(ph)
            .expect("physical placeholder replacement")
            .is_physical
    );
    assert!(
        !kernel
            .query_virtual_allocation(ph_upper)
            .expect("non-physical placeholder replacement")
            .is_physical
    );

    assert!(kernel.virtual_free(ph, 0, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER));
    assert!(
        !kernel
            .query_virtual_allocation(ph)
            .expect("reverted placeholder")
            .is_physical
    );
    assert!(kernel.virtual_free(ph_upper, 0, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER));
    assert!(kernel.virtual_free(ph, alloc_size, MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS));
    assert!(kernel.virtual_free(ph, 0, MEM_RELEASE));
}
