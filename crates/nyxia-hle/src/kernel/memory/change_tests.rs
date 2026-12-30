//! A change that the host refuses half way goes back to what was mapped before.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use nyxia_os::{
    ALLOCATION_GRANULARITY, HostMemory, MemoryProtection, OsError, OsResult, PhysicalMapping,
    PhysicalSection, VirtualRegion, default_clock, default_memory,
};
use nyxia_vfs::{LooseDirVfs, TitleVfs};

use super::{Check, PhysicalChange};
use crate::kernel::{KernelContext, MEM_RELEASE, PAGE_READONLY};

/// The host's memory, refusing one unmap: the `refuse`th one after it was set.
struct Refusing {
    inner: Box<dyn HostMemory>,
    refuse: AtomicUsize,
    readonly_protects: AtomicUsize,
}

impl Refusing {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            inner: default_memory(),
            refuse: AtomicUsize::new(0),
            readonly_protects: AtomicUsize::new(0),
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
        if prot == MemoryProtection::ReadOnly {
            self.readonly_protects.fetch_add(1, Ordering::AcqRel);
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
        self.inner.map_physical_runs(region, offset, len, runs)
    }
    fn unmap_physical(&self, region: &VirtualRegion, offset: usize, len: usize) -> OsResult<()> {
        if self.refuse.load(Ordering::SeqCst) != 0
            && self.refuse.fetch_sub(1, Ordering::SeqCst) == 1
        {
            return Err(OsError::Io(std::io::Error::from_raw_os_error(487)));
        }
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
    memory.refuse.store(2, Ordering::SeqCst);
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

    memory.refuse.store(2, Ordering::SeqCst);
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
    ctx.add_guest_pin_releaser(Arc::new(move |_| {
        if pin.lock().unwrap().take().is_some() {
            // Simulate a concurrent thread freeing the reservation after the pin drops.
            assert!(weak.upgrade().unwrap().virtual_free(va, 0, MEM_RELEASE));
            return vec![(va as u64, PAGE as u64)];
        }
        Vec::new()
    }));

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
