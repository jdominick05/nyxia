//! Guest memory ledger balance across the `Virtual*`, `XMem` and teardown paths (`#1155`).

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use nyxia_os::{
    ALLOCATION_GRANULARITY, HostClock, HostMemory, PhysicalMapping, PhysicalSection, default_clock,
    default_memory,
};
use nyxia_vfs::{LooseDirVfs, TitleVfs};

use super::{
    KernelContext, MEM_COMMIT, MEM_DECOMMIT, MEM_PHYSICAL, MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE,
    MEM_RESERVE, PAGE_READWRITE,
};
use crate::kernel::GuestMemoryLedgerSnapshot;

const G: usize = ALLOCATION_GRANULARITY;
const G64: u64 = ALLOCATION_GRANULARITY as u64;

fn ledger_kernel() -> Arc<KernelContext> {
    static SEQ: AtomicU64 = AtomicU64::new(1);
    let dir = std::env::temp_dir().join(format!(
        "nyxia-hle-mem-ledger-{}-{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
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
fn commit_decommit_release_and_failures_balance() {
    let ctx = ledger_kernel();
    let ledger = ctx.guest_memory_ledger();
    let empty = GuestMemoryLedgerSnapshot::default();

    let base = ctx.virtual_alloc(0, 4 * G, MEM_RESERVE, PAGE_READWRITE);
    assert_ne!(base, 0);
    assert_eq!(ledger.snapshot(), empty, "reserve alone commits nothing");

    assert_eq!(
        ctx.virtual_alloc(base, 3 * G, MEM_COMMIT, PAGE_READWRITE),
        base
    );
    // Committing an already committed range counts nothing twice.
    assert_eq!(ctx.virtual_alloc(base, G, MEM_COMMIT, PAGE_READWRITE), base);
    assert_eq!(ledger.snapshot().virtual_alloc_committed_bytes, 3 * G64);
    assert_eq!(ledger.snapshot().private_committed_bytes, 3 * G64);

    assert!(ctx.virtual_free(base + G, G, MEM_DECOMMIT));
    assert!(ctx.virtual_free(base + G, G, MEM_DECOMMIT));
    assert_eq!(ledger.snapshot().virtual_alloc_committed_bytes, 2 * G64);

    // Failed calls leave the counters alone.
    assert!(!ctx.virtual_free(base + 8 * G, G, MEM_DECOMMIT));
    assert!(!ctx.virtual_free(base, G, MEM_RELEASE));
    assert_eq!(ctx.virtual_alloc(base, G, MEM_COMMIT, 0), 0);
    assert_eq!(ledger.snapshot().private_committed_bytes, 2 * G64);

    assert!(ctx.virtual_free(base, 0, MEM_RELEASE));
    assert_eq!(ledger.snapshot(), empty);
}

#[test]
fn pin_rejected_frees_are_counted_by_pin_kind() {
    let ctx = ledger_kernel();
    let ledger = ctx.guest_memory_ledger();
    let base = ctx.virtual_alloc(0, 2 * G, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    assert_ne!(base, 0);

    let transient = ctx.pin_virtual_range(base, G).unwrap();
    assert!(!ctx.virtual_free(base, 0, MEM_RELEASE));
    drop(transient);
    let import = ctx.pin_virtual_range_for_import(base, G).unwrap();
    assert!(!ctx.virtual_free(base, G, MEM_DECOMMIT));
    assert!(!ctx.virtual_free(base, 0, MEM_RELEASE));
    // A range clear of the pin is not rejected.
    assert!(ctx.virtual_free(base + G, G, MEM_DECOMMIT));

    let snap = ledger.snapshot();
    assert_eq!(snap.other_pin_rejected_frees, 1);
    assert_eq!(snap.other_pin_rejected_bytes, 2 * G64);
    assert_eq!(snap.import_pin_rejected_frees, 2);
    assert_eq!(snap.import_pin_rejected_bytes, 3 * G64);
    assert_eq!(snap.private_committed_bytes, G64);

    drop(import);
    assert!(ctx.virtual_free(base, 0, MEM_RELEASE));
    assert_eq!(ledger.snapshot().private_committed_bytes, 0);
}

#[test]
fn physical_mappings_are_committed_but_not_private() {
    let ctx = ledger_kernel();
    let ledger = ctx.guest_memory_ledger();
    let backing = ctx.virtual_alloc_physical(0, 4 * G, 0);
    assert_ne!(backing, 0);
    let section = Arc::new(PhysicalSection::allocate(4 * G).unwrap());
    let run = PhysicalMapping {
        va_offset: 0,
        len: 4 * G,
        section,
        section_offset: 0,
    };
    let _ = ctx.map_physical_runs(backing, 4 * G, std::slice::from_ref(&run));
    assert_eq!(ledger.snapshot().mem_physical_committed_bytes, 4 * G64);
    assert_eq!(ledger.snapshot().private_committed_bytes, 0);

    // Remapping a sub-range counts it once; unmapping the middle leaves the two ends.
    let _ = ctx.map_physical_runs(
        backing,
        G,
        &[PhysicalMapping {
            va_offset: 0,
            len: G,
            section: Arc::clone(&run.section),
            section_offset: G64,
        }],
    );
    assert_eq!(ledger.snapshot().mem_physical_committed_bytes, 4 * G64);
    let _ = ctx.unmap_physical_range(backing + G, 2 * G);
    assert_eq!(ledger.snapshot().mem_physical_committed_bytes, 2 * G64);
    assert_eq!(ledger.snapshot().private_committed_bytes, 0);

    assert!(ctx.virtual_free(backing, 0, MEM_RELEASE));
    assert_eq!(ledger.snapshot(), GuestMemoryLedgerSnapshot::default());
}

#[test]
fn placeholder_replace_and_preserve_balance() {
    let ctx = ledger_kernel();
    let ledger = ctx.guest_memory_ledger();
    let base = ctx.virtual_alloc_placeholder(0, 2 * G, 0);
    assert_ne!(base, 0);
    assert!(ctx.virtual_free(base, G, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER));
    // A size that is not the whole piece fails without counting.
    assert_eq!(
        ctx.virtual_replace_placeholder(base, 2 * G, MEM_COMMIT, PAGE_READWRITE, 0),
        0
    );
    assert_eq!(ledger.snapshot(), GuestMemoryLedgerSnapshot::default());
    assert_eq!(
        ctx.virtual_replace_placeholder(base, G, MEM_COMMIT, PAGE_READWRITE, 0),
        base
    );
    assert_eq!(ledger.snapshot().xmem_virtual_alloc_committed_bytes, G64);
    assert_eq!(ledger.snapshot().private_committed_bytes, G64);
    assert!(ctx.virtual_free(base, 0, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER));
    assert_eq!(ledger.snapshot(), GuestMemoryLedgerSnapshot::default());
}

#[test]
fn placeholder_released_after_physical_use_counts_its_next_commit_as_virtual() {
    let ctx = ledger_kernel();
    let ledger = ctx.guest_memory_ledger();
    let base = ctx.virtual_alloc_placeholder(0, G, 0);
    assert_ne!(base, 0);
    assert_eq!(
        ctx.virtual_replace_placeholder(base, G, MEM_RESERVE | MEM_PHYSICAL, PAGE_READWRITE, 0),
        base
    );
    assert!(ctx.virtual_free(base, 0, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER));
    assert_eq!(
        ctx.virtual_replace_placeholder(base, G, MEM_COMMIT, PAGE_READWRITE, 0),
        base
    );
    assert_eq!(ledger.snapshot().xmem_virtual_alloc_committed_bytes, G64);
    assert_eq!(ledger.snapshot().mem_physical_committed_bytes, 0);
}

#[test]
fn default_xmem_blocks_and_context_teardown_balance() {
    let ctx = ledger_kernel();
    let ledger = ctx.guest_memory_ledger();
    let small = crate::gamecore::xmem_alloc_guest(&ctx, 100, 0);
    let large = crate::gamecore::xmem_alloc_guest(&ctx, G + 1, 0);
    assert!(!small.is_null() && !large.is_null());
    assert_eq!(
        ledger.snapshot().xmem_alloc_default_committed_bytes,
        100 + 2 * G64
    );
    crate::gamecore::xmem_free_guest(&ctx, small, 0);
    crate::gamecore::xmem_free_guest(&ctx, large, 0);
    crate::gamecore::xmem_free_guest(&ctx, large, 0);
    assert_eq!(ledger.snapshot(), GuestMemoryLedgerSnapshot::default());

    assert_ne!(
        ctx.virtual_alloc(0, G, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE),
        0
    );
    assert_eq!(ledger.snapshot().private_committed_bytes, G64);
    drop(ctx);
    assert_eq!(ledger.snapshot(), GuestMemoryLedgerSnapshot::default());
}
