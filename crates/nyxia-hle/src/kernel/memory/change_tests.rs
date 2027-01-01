//! A change that the host refuses half way goes back to what was mapped before.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use nyxia_os::{
    ALLOCATION_GRANULARITY, HostMemory, MemoryProtection, OsError, OsResult, PhysicalMapping,
    PhysicalSection, VirtualRegion, default_clock, default_memory,
};
use nyxia_vfs::{LooseDirVfs, TitleVfs};

use super::physical_change::{RollbackRunAction, rollback_run_action};
use super::{BackingAlias, Check, PageState, PhysicalChange, PhysicalPageMappingOp};
use crate::kernel::{
    ERROR_INVALID_ADDRESS, KernelContext, MEM_COMMIT, MEM_DECOMMIT, MEM_PRESERVE_PLACEHOLDER,
    MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE, get_last_error,
};

fn take_refusal(counter: &AtomicUsize) -> OsResult<()> {
    let hit = counter
        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| n.checked_sub(1))
        .is_ok_and(|prev| prev == 1);
    if hit {
        return Err(OsError::Io(std::io::Error::from_raw_os_error(487)));
    }
    Ok(())
}

/// The host's memory, able to refuse the `N`th unmap, map, or protect call after armed.
struct Refusing {
    inner: Box<dyn HostMemory>,
    refuse_unmap: AtomicUsize,
    refuse_map: AtomicUsize,
    refuse_protect: AtomicUsize,
    readonly_protects: AtomicUsize,
    noaccess_protects: AtomicUsize,
    unmap_calls: AtomicUsize,
    protect_calls: Mutex<Vec<(usize, usize, MemoryProtection)>>,
}

impl Refusing {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            inner: default_memory(),
            refuse_unmap: AtomicUsize::new(0),
            refuse_map: AtomicUsize::new(0),
            refuse_protect: AtomicUsize::new(0),
            readonly_protects: AtomicUsize::new(0),
            noaccess_protects: AtomicUsize::new(0),
            unmap_calls: AtomicUsize::new(0),
            protect_calls: Mutex::new(Vec::new()),
        })
    }
}

impl HostMemory for Refusing {
    fn page_size(&self) -> usize {
        self.inner.page_size()
    }
    fn allocation_granularity(&self) -> usize {
        self.inner.allocation_granularity()
    }
    fn reserve(&self, size: usize, alignment: usize) -> OsResult<VirtualRegion> {
        self.inner.reserve(size, alignment)
    }
    fn reserve_at(
        &self,
        preferred_base: Option<usize>,
        size: usize,
        alignment: usize,
    ) -> OsResult<VirtualRegion> {
        self.inner.reserve_at(preferred_base, size, alignment)
    }
    fn reserve_watched(&self, size: usize, alignment: usize) -> OsResult<VirtualRegion> {
        self.inner.reserve_watched(size, alignment)
    }
    fn commit(
        &self,
        region: &VirtualRegion,
        offset: usize,
        size: usize,
        prot: MemoryProtection,
    ) -> OsResult<()> {
        self.inner.commit(region, offset, size, prot)
    }
    fn decommit(&self, region: &VirtualRegion, offset: usize, size: usize) -> OsResult<()> {
        self.inner.decommit(region, offset, size)
    }
    fn protect(
        &self,
        region: &VirtualRegion,
        offset: usize,
        size: usize,
        prot: MemoryProtection,
    ) -> OsResult<()> {
        self.protect_calls
            .lock()
            .unwrap()
            .push((region.base() + offset, size, prot));
        take_refusal(&self.refuse_protect)?;
        if prot == MemoryProtection::ReadOnly {
            self.readonly_protects.fetch_add(1, Ordering::AcqRel);
        } else if prot == MemoryProtection::NoAccess {
            self.noaccess_protects.fetch_add(1, Ordering::AcqRel);
        }
        self.inner.protect(region, offset, size, prot)
    }
    fn reserve_physical_at(
        &self,
        preferred_base: Option<usize>,
        size: usize,
        alignment: usize,
    ) -> OsResult<VirtualRegion> {
        self.inner
            .reserve_physical_at(preferred_base, size, alignment)
    }
    fn map_physical_runs(
        &self,
        region: &VirtualRegion,
        offset: usize,
        len: usize,
        runs: &[PhysicalMapping],
    ) -> OsResult<()> {
        take_refusal(&self.refuse_map)?;
        self.inner.map_physical_runs(region, offset, len, runs)
    }
    fn unmap_physical(&self, region: &VirtualRegion, offset: usize, len: usize) -> OsResult<()> {
        self.unmap_calls.fetch_add(1, Ordering::AcqRel);
        take_refusal(&self.refuse_unmap)?;
        self.inner.unmap_physical(region, offset, len)
    }
    fn free(&self, region: VirtualRegion) -> OsResult<()> {
        self.inner.free(region)
    }
}

fn test_context(memory: Arc<Refusing>) -> Arc<KernelContext> {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    let dir = std::env::temp_dir().join(format!(
        "nyxia-hle-change-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let vfs: Arc<dyn TitleVfs> = Arc::new(LooseDirVfs::open(&dir).unwrap());
    let _ = std::fs::remove_dir_all(&dir);
    KernelContext::new(
        vfs,
        memory as Arc<dyn HostMemory>,
        Arc::from(default_clock()),
    )
}

#[test]
fn a_change_refused_by_the_host_leaves_the_earlier_pages_as_they_were() {
    const PAGE: usize = ALLOCATION_GRANULARITY;
    let memory = Refusing::new();
    let ctx = test_context(Arc::clone(&memory));
    let va = ctx.virtual_alloc_physical(0, 4 * PAGE, 0);
    assert_ne!(va, 0);
    let section = Arc::new(PhysicalSection::allocate(PAGE).unwrap());
    section.write_at(0, &[0x5A; 16]).unwrap();
    let view = PhysicalMapping {
        va_offset: 0,
        len: PAGE,
        section,
        section_offset: 0,
    };
    let at = |addr: usize, runs: &[PhysicalMapping]| PhysicalChange {
        addr,
        len: PAGE,
        runs: runs.to_vec(),
    };
    let one = std::slice::from_ref(&view);
    ctx.change_physical("test", &[at(va, one), at(va + 2 * PAGE, one)])
        .unwrap();
    memory.refuse_unmap.store(2, Ordering::SeqCst);
    let refused = ctx
        .change_physical("test", &[at(va, &[]), at(va + 2 * PAGE, &[])])
        .unwrap_err();
    assert_eq!(refused.check, Check::Host(487));
    assert_eq!(refused.addr, va + 2 * PAGE);
    for page in [va, va + 2 * PAGE] {
        let _pin = ctx.pin_virtual_range(page, PAGE).expect("still mapped");
        // SAFETY: the pin holds the page readable.
        assert_eq!(unsafe { std::ptr::read_volatile(page as *const u8) }, 0x5A);
    }
    assert!(ctx.resolve_physical_runs(va, PAGE).is_some());
}

#[test]
fn a_change_refused_by_the_host_restores_readonly_protection_on_earlier_pages() {
    const PAGE: usize = ALLOCATION_GRANULARITY;
    let memory = Refusing::new();
    let ctx = test_context(Arc::clone(&memory));
    let va = ctx.virtual_alloc_physical(0, 4 * PAGE, 0);
    assert_ne!(va, 0);
    let section = Arc::new(PhysicalSection::allocate(PAGE).unwrap());
    section.write_at(0, &[0x3C; 16]).unwrap();
    let view = PhysicalMapping {
        va_offset: 0,
        len: PAGE,
        section,
        section_offset: 0,
    };
    let at = |addr: usize, runs: &[PhysicalMapping]| PhysicalChange {
        addr,
        len: PAGE,
        runs: runs.to_vec(),
    };
    let one = std::slice::from_ref(&view);
    ctx.change_physical("test", &[at(va, one), at(va + 2 * PAGE, one)])
        .unwrap();
    ctx.virtual_protect(va, PAGE, PAGE_READONLY)
        .expect("protect readonly");
    let ro_before = memory.readonly_protects.load(Ordering::Acquire);

    memory.refuse_unmap.store(2, Ordering::SeqCst);
    let refused = ctx
        .change_physical("test", &[at(va, &[]), at(va + 2 * PAGE, &[])])
        .unwrap_err();
    assert_eq!(refused.check, Check::Host(487));
    // Rollback restored the page view and re-applied `MemoryProtection::ReadOnly` on the host.
    assert_eq!(
        memory.readonly_protects.load(Ordering::Acquire),
        ro_before + 1
    );
    let info = ctx
        .query_virtual_allocation(va)
        .expect("allocation still live");
    assert!(info.committed);
    assert_eq!(info.protection, PAGE_READONLY);
    let _pin = ctx.pin_virtual_range(va, PAGE).expect("still readable");
    // SAFETY: the pin holds the page readable.
    assert_eq!(unsafe { std::ptr::read_volatile(va as *const u8) }, 0x3C);
}

#[test]
fn a_call_refused_for_non_pin_reason_after_releasing_import_does_not_count_pin_refusal() {
    const PAGE: usize = ALLOCATION_GRANULARITY;
    let memory = Refusing::new();
    let ctx = test_context(memory);
    let va = ctx.virtual_alloc_physical(0, PAGE, 0);
    assert_ne!(va, 0);
    let section = Arc::new(PhysicalSection::allocate(PAGE).unwrap());
    let view = PhysicalMapping {
        va_offset: 0,
        len: PAGE,
        section,
        section_offset: 0,
    };
    ctx.change_physical(
        "test",
        &[PhysicalChange {
            addr: va,
            len: PAGE,
            runs: vec![view],
        }],
    )
    .unwrap();
    let pin = std::sync::Mutex::new(Some(
        ctx.pin_virtual_range_for_import(va, PAGE)
            .expect("import pin"),
    ));
    let weak = Arc::downgrade(&ctx);
    let releaser: super::GuestPinReleaser = Arc::new(move |_, _| {
        if pin.lock().unwrap().take().is_some() {
            // Simulate a concurrent thread freeing the reservation after the pin drops.
            assert!(weak.upgrade().unwrap().virtual_free(va, 0, MEM_RELEASE));
            return vec![(va as u64, PAGE as u64)];
        }
        Vec::new()
    });
    ctx.add_guest_pin_releaser(Arc::downgrade(&releaser));

    let refused = ctx
        .change_physical(
            "test",
            &[PhysicalChange {
                addr: va,
                len: PAGE,
                runs: Vec::new(),
            }],
        )
        .unwrap_err();
    assert_eq!(refused.check, Check::NotReserved);
    assert_eq!(refused.imports, 1);
    assert_eq!(refused.retries, 1);
    let snap = ctx.guest_memory_ledger().snapshot();
    assert_eq!(snap.remap_pinned_calls, 1);
    assert_eq!(snap.remap_released_imports, 1);
    assert_eq!(snap.remap_pin_refusals, 0);
}

#[test]
fn rollback_run_action_decides_each_page_run_state() {
    let rw = PageState {
        committed: true,
        protection: PAGE_READWRITE,
    };
    let ro = PageState {
        committed: true,
        protection: PAGE_READONLY,
    };
    let noaccess = PageState {
        committed: true,
        protection: PAGE_NOACCESS,
    };
    let bad = PageState {
        committed: true,
        protection: 0,
    };

    assert_eq!(
        rollback_run_action(PageState::UNCOMMITTED, false),
        RollbackRunAction::Keep
    );
    assert_eq!(rollback_run_action(rw, false), RollbackRunAction::Uncommit);
    assert_eq!(rollback_run_action(ro, false), RollbackRunAction::Uncommit);

    assert_eq!(rollback_run_action(rw, true), RollbackRunAction::Keep);
    assert_eq!(
        rollback_run_action(ro, true),
        RollbackRunAction::Protect(MemoryProtection::ReadOnly)
    );
    assert_eq!(
        rollback_run_action(noaccess, true),
        RollbackRunAction::Protect(MemoryProtection::NoAccess)
    );
    assert_eq!(
        rollback_run_action(PageState::UNCOMMITTED, true),
        RollbackRunAction::Protect(MemoryProtection::NoAccess)
    );
    assert_eq!(rollback_run_action(bad, true), RollbackRunAction::TearDown);
}

#[test]
fn a_refused_rollback_map_tears_down_and_marks_pages_uncommitted() {
    const PAGE: usize = ALLOCATION_GRANULARITY;
    let memory = Refusing::new();
    let ctx = test_context(Arc::clone(&memory));
    let va = ctx.virtual_alloc_physical(0, 4 * PAGE, 0);
    let dest = ctx.virtual_alloc_physical(0, PAGE, 0);
    assert_ne!(va, 0);
    assert_ne!(dest, 0);
    let section = Arc::new(PhysicalSection::allocate(PAGE).unwrap());
    section.write_at(0, &[0x5A; 16]).unwrap();
    let view = PhysicalMapping {
        va_offset: 0,
        len: PAGE,
        section,
        section_offset: 0,
    };
    let at = |addr: usize, runs: &[PhysicalMapping]| PhysicalChange {
        addr,
        len: PAGE,
        runs: runs.to_vec(),
    };
    let one = std::slice::from_ref(&view);
    ctx.change_physical("test", &[at(va, one), at(va + 2 * PAGE, one)])
        .unwrap();
    assert!(ctx.apply_xbox_page_mappings(&[PhysicalPageMappingOp::Map {
        dest_va: dest as u64,
        backing_va: va as u64,
        byte_len: PAGE as u64,
    }]));
    assert_eq!(
        ctx.resolve_backing_alias(dest as u64, PAGE as u64),
        BackingAlias::ContiguousBacking {
            backing_va: va as u64
        }
    );

    let committed_before = ctx
        .guest_memory_ledger()
        .snapshot()
        .mem_physical_committed_bytes;
    let unmaps_before = memory.unmap_calls.load(Ordering::Acquire);
    // Piece 1 refuses the unmap; during reverse rollback, piece 1 remaps (#1 ok) and piece 0's
    // remap refuses (#2 err), triggering best-effort teardown and marking piece 0 uncommitted.
    memory.refuse_unmap.store(2, Ordering::SeqCst);
    memory.refuse_map.store(2, Ordering::SeqCst);
    let refused = ctx
        .change_physical("test", &[at(va, &[]), at(va + 2 * PAGE, &[])])
        .unwrap_err();
    assert_eq!(refused.check, Check::Host(487));
    assert_eq!(refused.addr, va + 2 * PAGE);

    assert_eq!(
        memory.unmap_calls.load(Ordering::Acquire),
        unmaps_before + 3
    );
    assert!(ctx.pin_virtual_range(va, PAGE).is_none());
    assert!(ctx.resolve_physical_runs(va, PAGE).is_none());
    let lost = ctx.query_virtual_allocation(va).expect("reservation live");
    assert!(!lost.committed);
    assert_eq!(lost.protection, PAGE_NOACCESS);
    assert_eq!(
        ctx.resolve_backing_alias(dest as u64, PAGE as u64),
        BackingAlias::NotAliased
    );
    assert_eq!(
        ctx.guest_memory_ledger()
            .snapshot()
            .mem_physical_committed_bytes,
        committed_before - PAGE as u64
    );

    let _pin = ctx
        .pin_virtual_range(va + 2 * PAGE, PAGE)
        .expect("piece 1 restored");
    // SAFETY: the pin holds the page readable.
    assert_eq!(
        unsafe { std::ptr::read_volatile((va + 2 * PAGE) as *const u8) },
        0x5A
    );
}

#[test]
fn a_refused_map_change_with_refused_rollback_unmap_stays_uncommitted() {
    const PAGE: usize = ALLOCATION_GRANULARITY;
    let memory = Refusing::new();
    let ctx = test_context(Arc::clone(&memory));
    let va = ctx.virtual_alloc_physical(0, 4 * PAGE, 0);
    assert_ne!(va, 0);
    let section = Arc::new(PhysicalSection::allocate(PAGE).unwrap());
    let view = PhysicalMapping {
        va_offset: 0,
        len: PAGE,
        section,
        section_offset: 0,
    };
    let at = |addr: usize, runs: &[PhysicalMapping]| PhysicalChange {
        addr,
        len: PAGE,
        runs: runs.to_vec(),
    };
    let one = std::slice::from_ref(&view);

    let unmaps_before = memory.unmap_calls.load(Ordering::Acquire);
    // Piece 0 maps (#1 ok), piece 1 refuses map (#2 err); rollback unmaps piece 1 (#1 ok) and
    // refuses unmap on piece 0 (#2 err). Neither piece may appear committed.
    memory.refuse_map.store(2, Ordering::SeqCst);
    memory.refuse_unmap.store(2, Ordering::SeqCst);
    let refused = ctx
        .change_physical("test", &[at(va, one), at(va + 2 * PAGE, one)])
        .unwrap_err();
    assert_eq!(refused.check, Check::Host(487));
    assert_eq!(refused.addr, va + 2 * PAGE);
    assert_eq!(
        memory.unmap_calls.load(Ordering::Acquire),
        unmaps_before + 2
    );
    for page in [va, va + 2 * PAGE] {
        assert!(ctx.pin_virtual_range(page, PAGE).is_none());
        assert!(ctx.resolve_physical_runs(page, PAGE).is_none());
        let info = ctx
            .query_virtual_allocation(page)
            .expect("reservation live");
        assert!(!info.committed);
        assert_eq!(info.protection, PAGE_NOACCESS);
    }
}

#[test]
fn a_refused_change_over_private_and_section_pages_uncommits_lost_private_pages_only() {
    const PAGE: usize = ALLOCATION_GRANULARITY;
    let memory = Refusing::new();
    let ctx = test_context(Arc::clone(&memory));
    let va = ctx.virtual_alloc_physical(0, 4 * PAGE, 0);
    assert_ne!(va, 0);
    let section = Arc::new(PhysicalSection::allocate(PAGE).unwrap());
    section.write_at(0, &[0x3C; 16]).unwrap();
    let view = PhysicalMapping {
        va_offset: 0,
        len: PAGE,
        section,
        section_offset: 0,
    };
    let at = |addr: usize, runs: &[PhysicalMapping]| PhysicalChange {
        addr,
        len: PAGE,
        runs: runs.to_vec(),
    };
    let one = std::slice::from_ref(&view);
    ctx.change_physical("test", &[at(va + PAGE, one), at(va + 2 * PAGE, one)])
        .unwrap();

    // Privately commit `va` beside section-backed `va + PAGE`, and mark both read-only.
    assert_eq!(ctx.virtual_alloc(va, PAGE, MEM_COMMIT, PAGE_READWRITE), va);
    // SAFETY: `va` was just privately committed read-write.
    unsafe { std::ptr::write_volatile(va as *mut u8, 0xAA) };
    ctx.virtual_protect(va, PAGE, PAGE_READONLY)
        .expect("protect private page readonly");
    ctx.virtual_protect(va + PAGE, PAGE, PAGE_READONLY)
        .expect("protect section page readonly");
    assert_eq!(
        ctx.guest_memory_ledger().snapshot().private_committed_bytes,
        PAGE as u64
    );

    memory.protect_calls.lock().unwrap().clear();
    memory.refuse_unmap.store(2, Ordering::SeqCst);
    let refused = ctx
        .change_physical(
            "test",
            &[
                PhysicalChange {
                    addr: va,
                    len: 2 * PAGE,
                    runs: Vec::new(),
                },
                at(va + 2 * PAGE, &[]),
            ],
        )
        .unwrap_err();
    assert_eq!(refused.check, Check::Host(487));
    assert_eq!(refused.addr, va + 2 * PAGE);

    // The private page lost its content and is unmapped on the host: it must be marked
    // uncommitted and must never receive a `protect` call during rollback.
    assert!(ctx.pin_virtual_range(va, PAGE).is_none());
    let priv_info = ctx.query_virtual_allocation(va).expect("reservation live");
    assert!(!priv_info.committed);
    assert_eq!(priv_info.protection, PAGE_NOACCESS);
    assert_eq!(
        ctx.guest_memory_ledger().snapshot().private_committed_bytes,
        0
    );
    assert_eq!(
        memory.protect_calls.lock().unwrap().as_slice(),
        &[(va + PAGE, PAGE, MemoryProtection::ReadOnly)]
    );

    // The neighbouring section-backed page stays mapped, read-only, and readable.
    let sec_info = ctx
        .query_virtual_allocation(va + PAGE)
        .expect("reservation live");
    assert!(sec_info.committed);
    assert_eq!(sec_info.protection, PAGE_READONLY);
    let sec_pin = ctx
        .pin_virtual_range(va + PAGE, PAGE)
        .expect("section page restored");
    // SAFETY: the pin holds the section page readable.
    assert_eq!(
        unsafe { std::ptr::read_volatile((va + PAGE) as *const u8) },
        0x3C
    );
    drop(sec_pin);

    // A standalone privately committed page (empty `views` in rollback) also becomes uncommitted.
    assert_eq!(ctx.virtual_alloc(va, PAGE, MEM_COMMIT, PAGE_READWRITE), va);
    // SAFETY: `va` was privately committed read-write.
    unsafe { std::ptr::write_volatile(va as *mut u8, 0xBB) };
    memory.refuse_unmap.store(2, Ordering::SeqCst);
    let refused = ctx
        .change_physical("test", &[at(va, &[]), at(va + 2 * PAGE, &[])])
        .unwrap_err();
    assert_eq!(refused.check, Check::Host(487));
    assert!(ctx.pin_virtual_range(va, PAGE).is_none());
    let priv_again = ctx.query_virtual_allocation(va).expect("reservation live");
    assert!(!priv_again.committed);
    assert_eq!(priv_again.protection, PAGE_NOACCESS);
    assert_eq!(
        ctx.guest_memory_ledger().snapshot().private_committed_bytes,
        0
    );
    let _p1_pin = ctx
        .pin_virtual_range(va + 2 * PAGE, PAGE)
        .expect("piece 1 restored");
    // SAFETY: the pin holds piece 1 readable.
    assert_eq!(
        unsafe { std::ptr::read_volatile((va + 2 * PAGE) as *const u8) },
        0x3C
    );
}

#[test]
fn a_refused_rollback_protect_on_readonly_page_tears_down_only_that_slot() {
    const PAGE: usize = ALLOCATION_GRANULARITY;
    let memory = Refusing::new();
    let ctx = test_context(Arc::clone(&memory));
    let va = ctx.virtual_alloc_physical(0, 4 * PAGE, 0);
    let dest = ctx.virtual_alloc_physical(0, PAGE, 0);
    assert_ne!(va, 0);
    assert_ne!(dest, 0);

    // Map one coalesced 2-page section at `va..va + 2*PAGE` and a third page at `va + 2*PAGE`.
    let pair = Arc::new(PhysicalSection::allocate(2 * PAGE).unwrap());
    pair.write_at(0, &[0x11; 16]).unwrap();
    pair.write_at(PAGE, &[0x22; 16]).unwrap();
    let tail = Arc::new(PhysicalSection::allocate(PAGE).unwrap());
    tail.write_at(0, &[0x33; 16]).unwrap();
    ctx.change_physical(
        "test",
        &[
            PhysicalChange {
                addr: va,
                len: 2 * PAGE,
                runs: vec![PhysicalMapping {
                    va_offset: 0,
                    len: 2 * PAGE,
                    section: pair,
                    section_offset: 0,
                }],
            },
            PhysicalChange {
                addr: va + 2 * PAGE,
                len: PAGE,
                runs: vec![PhysicalMapping {
                    va_offset: 0,
                    len: PAGE,
                    section: tail,
                    section_offset: 0,
                }],
            },
        ],
    )
    .unwrap();
    assert!(ctx.apply_xbox_page_mappings(&[PhysicalPageMappingOp::Map {
        dest_va: dest as u64,
        backing_va: va as u64,
        byte_len: PAGE as u64,
    }]));
    ctx.virtual_protect(va, PAGE, PAGE_READONLY)
        .expect("protect first page readonly");

    let unmaps_before = memory.unmap_calls.load(Ordering::Acquire);
    memory.refuse_unmap.store(2, Ordering::SeqCst);
    memory.refuse_protect.store(1, Ordering::SeqCst);
    let refused = ctx
        .change_physical(
            "test",
            &[
                PhysicalChange {
                    addr: va,
                    len: 2 * PAGE,
                    runs: Vec::new(),
                },
                PhysicalChange {
                    addr: va + 2 * PAGE,
                    len: PAGE,
                    runs: Vec::new(),
                },
            ],
        )
        .unwrap_err();
    assert_eq!(refused.check, Check::Host(487));
    assert_eq!(refused.addr, va + 2 * PAGE);
    assert_eq!(
        memory.unmap_calls.load(Ordering::Acquire),
        unmaps_before + 3
    );

    // The read-only slot whose protection could not be restored was torn down cleanly.
    assert!(ctx.pin_virtual_range(va, PAGE).is_none());
    assert!(ctx.resolve_physical_runs(va, PAGE).is_none());
    let ro_info = ctx.query_virtual_allocation(va).expect("reservation live");
    assert!(!ro_info.committed);
    assert_eq!(ro_info.protection, PAGE_NOACCESS);
    assert_eq!(
        ctx.resolve_backing_alias(dest as u64, PAGE as u64),
        BackingAlias::NotAliased
    );

    // The adjacent read-write slot in the same coalesced view and piece 1 survived.
    let _rw_pin = ctx
        .pin_virtual_range(va + PAGE, PAGE)
        .expect("sibling rw page survived");
    // SAFETY: the pin holds the sibling page readable.
    assert_eq!(
        unsafe { std::ptr::read_volatile((va + PAGE) as *const u8) },
        0x22
    );
    assert!(ctx.resolve_physical_runs(va + PAGE, PAGE).is_some());

    let _p1_pin = ctx
        .pin_virtual_range(va + 2 * PAGE, PAGE)
        .expect("piece 1 survived");
    // SAFETY: the pin holds piece 1 readable.
    assert_eq!(
        unsafe { std::ptr::read_volatile((va + 2 * PAGE) as *const u8) },
        0x33
    );
}

#[test]
fn a_refused_change_restores_subpage_decommit_noaccess_inside_physical_view() {
    const PAGE: usize = ALLOCATION_GRANULARITY;
    let memory = Refusing::new();
    let host_page = memory.page_size();
    if host_page >= PAGE {
        return;
    }
    let ctx = test_context(Arc::clone(&memory));
    let va = ctx.virtual_alloc_physical(0, 4 * PAGE, 0);
    assert_ne!(va, 0);
    let section = Arc::new(PhysicalSection::allocate(PAGE).unwrap());
    section.write_at(host_page, &[0x77; 16]).unwrap();
    let view = PhysicalMapping {
        va_offset: 0,
        len: PAGE,
        section,
        section_offset: 0,
    };
    let at = |addr: usize, runs: &[PhysicalMapping]| PhysicalChange {
        addr,
        len: PAGE,
        runs: runs.to_vec(),
    };
    let one = std::slice::from_ref(&view);
    ctx.change_physical("test", &[at(va, one), at(va + 2 * PAGE, one)])
        .unwrap();
    assert!(ctx.virtual_free(va, host_page, MEM_DECOMMIT));

    let noaccess_before = memory.noaccess_protects.load(Ordering::Acquire);
    memory.refuse_unmap.store(2, Ordering::SeqCst);
    let refused = ctx
        .change_physical("test", &[at(va, &[]), at(va + 2 * PAGE, &[])])
        .unwrap_err();
    assert_eq!(refused.check, Check::Host(487));
    assert_eq!(
        memory.noaccess_protects.load(Ordering::Acquire),
        noaccess_before + 1
    );
    assert!(ctx.pin_virtual_range(va, host_page).is_none());
    let head = ctx.query_virtual_allocation(va).expect("reservation live");
    assert!(!head.committed);
    assert_eq!(head.protection, PAGE_NOACCESS);

    let _tail = ctx
        .pin_virtual_range(va + host_page, PAGE - host_page)
        .expect("committed tail restored");
    // SAFETY: the pin holds the committed tail readable.
    assert_eq!(
        unsafe { std::ptr::read_volatile((va + host_page) as *const u8) },
        0x77
    );
}

#[test]
fn dead_guest_pin_releasers_are_pruned_on_release_and_insert() {
    const PAGE: usize = ALLOCATION_GRANULARITY;
    let ctx = test_context(Refusing::new());
    let va = ctx.virtual_alloc_physical(0, PAGE, 0);
    assert_ne!(va, 0);
    let section = Arc::new(PhysicalSection::allocate(PAGE).unwrap());
    let view = PhysicalMapping {
        va_offset: 0,
        len: PAGE,
        section,
        section_offset: 0,
    };
    ctx.change_physical(
        "test",
        &[PhysicalChange {
            addr: va,
            len: PAGE,
            runs: vec![view],
        }],
    )
    .unwrap();

    let dead_calls = Arc::new(AtomicUsize::new(0));
    let dead_calls_inner = Arc::clone(&dead_calls);
    let releaser_dead: super::GuestPinReleaser = Arc::new(move |_, _| {
        dead_calls_inner.fetch_add(1, Ordering::AcqRel);
        Vec::new()
    });
    ctx.add_guest_pin_releaser(Arc::downgrade(&releaser_dead));

    let pin = std::sync::Mutex::new(Some(
        ctx.pin_virtual_range_for_import(va, PAGE)
            .expect("import pin"),
    ));
    let live_calls = Arc::new(AtomicUsize::new(0));
    let live_calls_inner = Arc::clone(&live_calls);
    let releaser_live: super::GuestPinReleaser = Arc::new(move |_, _| {
        live_calls_inner.fetch_add(1, Ordering::AcqRel);
        if pin.lock().unwrap().take().is_some() {
            return vec![(va as u64, PAGE as u64)];
        }
        Vec::new()
    });
    ctx.add_guest_pin_releaser(Arc::downgrade(&releaser_live));
    // Re-registering the same weak releaser must not duplicate the slot.
    ctx.add_guest_pin_releaser(Arc::downgrade(&releaser_live));
    assert_eq!(ctx.guest_pin_releaser_count(), 2);

    // Dropping the first owner leaves a dead weak entry; the next unmap invokes only the live
    // releaser and prunes the dead entry.
    drop(releaser_dead);
    ctx.change_physical(
        "test",
        &[PhysicalChange {
            addr: va,
            len: PAGE,
            runs: Vec::new(),
        }],
    )
    .unwrap();
    assert_eq!(dead_calls.load(Ordering::Acquire), 0);
    assert_eq!(live_calls.load(Ordering::Acquire), 1);
    assert_eq!(ctx.guest_pin_releaser_count(), 1);

    // Dropping the remaining owner and inserting a new one prunes the dead entry on insert.
    drop(releaser_live);
    let releaser_next: super::GuestPinReleaser = Arc::new(|_, _| Vec::new());
    ctx.add_guest_pin_releaser(Arc::downgrade(&releaser_next));
    assert_eq!(ctx.guest_pin_releaser_count(), 1);

    // Passing an already-dead weak releaser prunes dead slots without inserting a dead entry.
    let dead_weak = Arc::downgrade(&releaser_next);
    drop(releaser_next);
    ctx.add_guest_pin_releaser(dead_weak);
    assert_eq!(ctx.guest_pin_releaser_count(), 0);
}

#[test]
fn sparse_alias_clearer_fires_on_unpinned_free_decommit_and_unmap_only_when_cleared() {
    const PAGE: usize = ALLOCATION_GRANULARITY;
    let ctx = test_context(Refusing::new());

    let seen: Arc<Mutex<Vec<(u64, u64)>>> = Arc::new(Mutex::new(Vec::new()));
    let seen_cb = Arc::clone(&seen);
    let weak_ctx = Arc::downgrade(&ctx);
    let clearer: super::GuestSparseAliasClearer = Arc::new(move |ranges| {
        // Must never hold `virtual_memory` across alias clearer callbacks.
        assert!(
            weak_ctx
                .upgrade()
                .unwrap()
                .virtual_memory
                .try_write()
                .is_ok(),
            "virtual_memory must be unlocked when notifying sparse alias clearer"
        );
        seen_cb.lock().unwrap().extend_from_slice(ranges);
    });
    ctx.add_guest_sparse_alias_clearer(Arc::downgrade(&clearer));
    ctx.add_guest_sparse_alias_clearer(Arc::downgrade(&clearer));
    assert_eq!(ctx.guest_sparse_alias_clearer_count(), 1);

    let section = Arc::new(PhysicalSection::allocate(2 * PAGE).unwrap());
    let backing = ctx.virtual_alloc_physical(0, 2 * PAGE, 0);
    let dest_unmap = ctx.virtual_alloc_physical(0, PAGE, 0);
    let dest_release = ctx.virtual_alloc_physical(0, PAGE, 0);
    let unrelated = ctx.virtual_alloc(0, PAGE, MEM_COMMIT, PAGE_READWRITE);
    assert!(backing != 0 && dest_unmap != 0 && dest_release != 0 && unrelated != 0);

    // Map backing pages so `apply_xbox_page_mappings` can alias them.
    ctx.change_physical(
        "test",
        &[PhysicalChange {
            addr: backing,
            len: 2 * PAGE,
            runs: vec![PhysicalMapping {
                va_offset: 0,
                len: 2 * PAGE,
                section,
                section_offset: 0,
            }],
        }],
    )
    .unwrap();
    assert!(seen.lock().unwrap().is_empty());

    // Unrelated unpinned free with no overlapping aliases must NOT invoke the clearer.
    assert!(ctx.virtual_free(unrelated, 0, MEM_RELEASE));
    assert!(seen.lock().unwrap().is_empty());

    // Create aliases:
    // - dest_unmap -> backing page 0
    // - dest_release -> backing page 1
    assert!(ctx.apply_xbox_page_mappings(&[
        PhysicalPageMappingOp::Map {
            dest_va: dest_unmap as u64,
            backing_va: backing as u64,
            byte_len: PAGE as u64,
        },
        PhysicalPageMappingOp::Map {
            dest_va: dest_release as u64,
            backing_va: (backing + PAGE) as u64,
            byte_len: PAGE as u64,
        },
    ]));

    // 1. Unpinned `unmap_physical_range` on `dest_unmap` clears its alias and notifies callback.
    assert_eq!(
        ctx.unmap_physical_range(dest_unmap, PAGE),
        super::PhysicalMapTargetOutcome::Mapped
    );
    assert_eq!(
        std::mem::take(&mut *seen.lock().unwrap()),
        vec![(dest_unmap as u64, (dest_unmap + PAGE) as u64)]
    );

    // 2. Unpinned `MEM_RELEASE` on `dest_release` clears its alias and notifies callback.
    assert!(ctx.virtual_free(dest_release, 0, MEM_RELEASE));
    assert_eq!(
        std::mem::take(&mut *seen.lock().unwrap()),
        vec![(dest_release as u64, (dest_release + PAGE) as u64)]
    );

    // 3. Re-alias a committed regular range's sibling physical page, then verify unpinned
    //    `MEM_DECOMMIT` on a backing page clears the alias and notifies callback.
    let dest_decommit = ctx.virtual_alloc_physical(0, PAGE, 0);
    assert_ne!(dest_decommit, 0);
    assert!(ctx.apply_xbox_page_mappings(&[PhysicalPageMappingOp::Map {
        dest_va: dest_decommit as u64,
        backing_va: backing as u64,
        byte_len: PAGE as u64,
    }]));
    assert!(ctx.virtual_free(backing, PAGE, MEM_DECOMMIT));
    assert_eq!(
        std::mem::take(&mut *seen.lock().unwrap()),
        vec![(backing as u64, (backing + PAGE) as u64)]
    );
    assert_eq!(
        ctx.resolve_backing_alias(dest_decommit as u64, PAGE as u64),
        BackingAlias::NotAliased
    );

    // 4. Dead weak clearer is pruned on next notification / insert.
    let dead_weak = Arc::downgrade(&clearer);
    drop(clearer);
    ctx.add_guest_sparse_alias_clearer(dead_weak);
    assert_eq!(ctx.guest_sparse_alias_clearer_count(), 0);
}

#[test]
fn virtual_free_variants_evict_import_pins_with_all_scope_without_holding_lock() {
    const PAGE: usize = ALLOCATION_GRANULARITY;
    let ctx = test_context(Refusing::new());
    let base_rel = ctx.virtual_alloc(0, PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    let base_dec = ctx.virtual_alloc(0, PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    let base_ph = ctx.virtual_alloc_placeholder(0, PAGE, 0);
    assert_ne!(base_rel, 0);
    assert_ne!(base_dec, 0);
    assert_ne!(base_ph, 0);
    assert_eq!(
        ctx.virtual_replace_placeholder(base_ph, PAGE, MEM_COMMIT, PAGE_READWRITE, 0),
        base_ph
    );

    let pins = Arc::new(std::sync::Mutex::new(vec![
        (
            base_rel,
            ctx.pin_virtual_range_for_import(base_rel, PAGE)
                .expect("release pin"),
        ),
        (
            base_dec,
            ctx.pin_virtual_range_for_import(base_dec, PAGE)
                .expect("decommit pin"),
        ),
        (
            base_ph,
            ctx.pin_virtual_range_for_import(base_ph, PAGE)
                .expect("placeholder pin"),
        ),
    ]));
    let weak = Arc::downgrade(&ctx);
    let scopes = Arc::new(std::sync::Mutex::new(Vec::new()));
    let pins_c = Arc::clone(&pins);
    let scopes_c = Arc::clone(&scopes);
    let releaser: super::GuestPinReleaser = Arc::new(move |ranges, scope| {
        scopes_c.lock().unwrap().push(scope);
        let ctx = weak.upgrade().expect("live kernel");
        let mut guard = pins_c.lock().unwrap();
        let mut evicted = Vec::new();
        guard.retain(|(addr, _)| {
            let hit = ranges
                .iter()
                .any(|&(s, e)| s < (*addr + PAGE) as u64 && (*addr as u64) < e);
            if hit {
                // Re-entering `virtual_memory.read()` proves the write lock was dropped first.
                assert!(ctx.query_virtual_allocation(*addr).is_some());
                evicted.push((*addr as u64, PAGE as u64));
                false
            } else {
                true
            }
        });
        evicted
    });
    ctx.add_guest_pin_releaser(Arc::downgrade(&releaser));

    assert!(ctx.virtual_free(base_rel, 0, MEM_RELEASE));
    assert!(ctx.query_virtual_allocation(base_rel).is_none());

    assert!(ctx.virtual_free(base_dec, PAGE, MEM_DECOMMIT));
    assert!(
        ctx.query_virtual_allocation(base_dec)
            .is_some_and(|i| !i.committed)
    );

    assert!(ctx.virtual_free(base_ph, 0, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER));
    // Placeholder is preserved as uncommitted, not removed.
    assert!(
        ctx.query_virtual_allocation(base_ph)
            .is_some_and(|i| !i.committed)
    );

    let seen = scopes.lock().unwrap();
    assert_eq!(seen.len(), 3);
    assert!(seen.iter().all(|&s| s == super::PinReleaseScope::All));

    assert!(ctx.virtual_free(base_dec, 0, MEM_RELEASE));
    assert!(ctx.virtual_free(base_ph, 0, MEM_RELEASE));
}

#[test]
fn virtual_free_non_evictable_pin_fails_closed_without_invoking_releaser() {
    const PAGE: usize = ALLOCATION_GRANULARITY;
    let ctx = test_context(Refusing::new());
    let base = ctx.virtual_alloc(0, PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    assert_ne!(base, 0);

    let calls = Arc::new(AtomicUsize::new(0));
    let calls_c = Arc::clone(&calls);
    let releaser: super::GuestPinReleaser = Arc::new(move |_, _| {
        calls_c.fetch_add(1, Ordering::AcqRel);
        Vec::new()
    });
    ctx.add_guest_pin_releaser(Arc::downgrade(&releaser));

    let pin = ctx.pin_virtual_range(base, PAGE).expect("host pin");
    let start = std::time::Instant::now();
    assert!(!ctx.virtual_free(base, 0, MEM_RELEASE));
    assert!(
        start.elapsed() < std::time::Duration::from_millis(500),
        "non-evictable Other pin must fail fast without waiting on PIN_WAIT"
    );
    assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);
    assert_eq!(calls.load(Ordering::Acquire), 0);
    assert_eq!(
        ctx.guest_memory_ledger()
            .snapshot()
            .other_pin_rejected_frees,
        1
    );

    drop(pin);
    assert!(ctx.virtual_free(base, 0, MEM_RELEASE));
}
