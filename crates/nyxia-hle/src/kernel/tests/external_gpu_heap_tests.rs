use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use nyxia_os::{
    ALLOCATION_GRANULARITY, HostMemory, MemoryProtection, OsResult, PhysicalMapping, VirtualRegion,
    default_clock, default_memory,
};
use nyxia_vfs::LooseDirVfs;

use crate::kernel::{
    ERROR_INVALID_ADDRESS, ERROR_SUCCESS, GUEST_VA_LIMIT_40BIT, GpuHeapAllocation,
    GuestGpuHeapAllocator, KernelContext, MEM_COMMIT, MEM_DECOMMIT, MEM_PHYSICAL, MEM_RELEASE,
    MEM_RESERVE, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE, VirtualAllocationInfo,
    VirtualAllocationOrigin, get_last_error,
};

const MEM_GRAPHICS: u32 = 0x1000_0000;

type XMemVirtualAllocFn =
    unsafe extern "win64" fn(*mut c_void, usize, u32, u64, u32) -> *mut c_void;

struct SpyMemory {
    inner: Box<dyn HostMemory>,
    commit_calls: AtomicUsize,
    decommit_calls: AtomicUsize,
    protect_calls: AtomicUsize,
    free_calls: AtomicUsize,
}

impl SpyMemory {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            inner: default_memory(),
            commit_calls: AtomicUsize::new(0),
            decommit_calls: AtomicUsize::new(0),
            protect_calls: AtomicUsize::new(0),
            free_calls: AtomicUsize::new(0),
        })
    }

    fn reset_counts(&self) {
        self.commit_calls.store(0, Ordering::SeqCst);
        self.decommit_calls.store(0, Ordering::SeqCst);
        self.protect_calls.store(0, Ordering::SeqCst);
        self.free_calls.store(0, Ordering::SeqCst);
    }
}

impl HostMemory for SpyMemory {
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
        self.commit_calls.fetch_add(1, Ordering::SeqCst);
        self.inner.commit(region, offset, size, prot)
    }
    fn decommit(&self, region: &VirtualRegion, offset: usize, size: usize) -> OsResult<()> {
        self.decommit_calls.fetch_add(1, Ordering::SeqCst);
        self.inner.decommit(region, offset, size)
    }
    fn protect(
        &self,
        region: &VirtualRegion,
        offset: usize,
        size: usize,
        prot: MemoryProtection,
    ) -> OsResult<()> {
        self.protect_calls.fetch_add(1, Ordering::SeqCst);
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
        self.inner.unmap_physical(region, offset, len)
    }
    fn free(&self, region: VirtualRegion) -> OsResult<()> {
        self.free_calls.fetch_add(1, Ordering::SeqCst);
        self.inner.free(region)
    }
}

struct StubGpuHeapAllocator {
    next_base: AtomicU64,
    next_token: AtomicU64,
    allocs: Mutex<Vec<GpuHeapAllocation>>,
    retired: Mutex<Vec<GpuHeapAllocation>>,
    on_retire_query_kernel: Mutex<Option<Arc<KernelContext>>>,
}

impl StubGpuHeapAllocator {
    fn new(start_base: u64) -> Arc<Self> {
        Arc::new(Self {
            next_base: AtomicU64::new(start_base),
            next_token: AtomicU64::new(1),
            allocs: Mutex::new(Vec::new()),
            retired: Mutex::new(Vec::new()),
            on_retire_query_kernel: Mutex::new(None),
        })
    }

    fn retired_count(&self) -> usize {
        self.retired.lock().unwrap_or_else(|e| e.into_inner()).len()
    }

    fn alloc_count(&self) -> usize {
        self.allocs.lock().unwrap_or_else(|e| e.into_inner()).len()
    }
}

impl GuestGpuHeapAllocator for StubGpuHeapAllocator {
    fn try_alloc(&self, size: usize, alignment: usize) -> Option<GpuHeapAllocation> {
        let align = alignment.max(ALLOCATION_GRANULARITY) as u64;
        let base = self
            .next_base
            .fetch_add(size as u64 + align, Ordering::SeqCst);
        let token = self.next_token.fetch_add(1, Ordering::SeqCst);
        let alloc = GpuHeapAllocation {
            base: base as usize,
            size,
            token,
            gpu_bda: 0x8000_0000 + token * 0x10_0000,
        };
        self.allocs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(alloc);
        Some(alloc)
    }

    fn retire(&self, allocation: GpuHeapAllocation) {
        if let Some(kernel) = self
            .on_retire_query_kernel
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
        {
            // Must succeed without deadlocking because `retire` is invoked outside the lock.
            assert!(kernel.query_virtual_allocation(allocation.base).is_none());
        }
        self.retired
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(allocation);
    }
}

struct TempDir(std::path::PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "nyxia-ext-gpu-heap-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn resolve_xmem_virtual_alloc() -> XMemVirtualAllocFn {
    let mut registry = crate::exports::ExportRegistry::new();
    crate::gamecore::register_gamecore_exports(&mut registry);
    let addr = registry
        .resolve(
            "xmem",
            &crate::pe::ImportSymbol::Name {
                hint: 0,
                name: "XMemVirtualAlloc".to_string(),
            },
        )
        .expect("XMemVirtualAlloc export");
    // SAFETY: resolved export matches the public 5-argument `XMemVirtualAlloc` Win64 signature.
    unsafe { std::mem::transmute(addr) }
}

fn make_kernel_with_spy() -> (TempDir, Arc<KernelContext>, Arc<SpyMemory>) {
    let dir = TempDir::new("basic");
    let vfs = Arc::new(LooseDirVfs::open(&dir.0).unwrap());
    let spy = SpyMemory::new();
    let kernel = KernelContext::new(
        vfs,
        Arc::clone(&spy) as Arc<dyn HostMemory>,
        Arc::from(default_clock()),
    );
    (dir, kernel, spy)
}

#[test]
fn external_gpu_heap_lifecycle_never_calls_os_memory_and_honors_pins() {
    let (_dir, kernel, spy) = make_kernel_with_spy();
    let alloc = StubGpuHeapAllocator::new(0x5000_0000);
    assert!(kernel.set_gpu_heap_allocator(Arc::clone(&alloc) as Arc<dyn GuestGpuHeapAllocator>));
    assert!(!kernel.set_gpu_heap_allocator(Arc::clone(&alloc) as Arc<dyn GuestGpuHeapAllocator>));
    assert!(kernel.gpu_heap_allocator().is_some());
    *alloc
        .on_retire_query_kernel
        .lock()
        .unwrap_or_else(|e| e.into_inner()) = Some(Arc::clone(&kernel));

    let size = 2 * ALLOCATION_GRANULARITY;
    let base = kernel
        .virtual_alloc_graphics(0, size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)
        .expect("external gpu heap allocation");
    assert_eq!(base, 0x5000_0000);
    assert_eq!(
        kernel.query_virtual_allocation(base),
        Some(VirtualAllocationInfo {
            allocation_base: base,
            allocation_size: size,
            region_base: base,
            region_size: size,
            committed: true,
            protection: PAGE_READWRITE,
            is_physical: false,
            is_gpu_coherent: true,
            origin: VirtualAllocationOrigin::XMemGraphics,
        })
    );

    spy.reset_counts();

    // Commit and decommit are safe logical no-ops that never touch OS memory.
    assert_eq!(
        kernel.virtual_alloc(base, ALLOCATION_GRANULARITY, MEM_COMMIT, PAGE_READWRITE),
        base
    );
    assert!(kernel.virtual_free(base, ALLOCATION_GRANULARITY, MEM_DECOMMIT));
    assert_eq!(
        kernel.query_virtual_allocation(base).unwrap().committed,
        true
    );

    // VirtualProtect updates tracked logical protection without OS VirtualProtect.
    let old = kernel
        .virtual_protect(base, ALLOCATION_GRANULARITY, PAGE_READONLY)
        .expect("logical protect");
    assert_eq!(old, PAGE_READWRITE);
    assert_eq!(
        kernel.query_virtual_allocation(base).unwrap().protection,
        PAGE_READONLY
    );

    // Restore RW so writable pin succeeds.
    assert_eq!(
        kernel
            .virtual_protect(base, ALLOCATION_GRANULARITY, PAGE_READWRITE)
            .unwrap(),
        PAGE_READONLY
    );

    let rpin = kernel.pin_virtual_range(base, size).expect("readable pin");
    let wpin = kernel
        .pin_virtual_range_writable(base, ALLOCATION_GRANULARITY)
        .expect("writable pin");

    // While pinned, release, decommit, and revoking protections fail closed.
    assert!(!kernel.virtual_free(base, 0, MEM_RELEASE));
    assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);
    assert!(!kernel.virtual_free(base, ALLOCATION_GRANULARITY, MEM_DECOMMIT));
    assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);
    assert!(
        kernel
            .virtual_protect(base, ALLOCATION_GRANULARITY, PAGE_NOACCESS)
            .is_err()
    );
    assert!(
        kernel
            .virtual_protect(base, ALLOCATION_GRANULARITY, PAGE_READONLY)
            .is_err()
    );
    assert_eq!(alloc.retired_count(), 0);

    drop(wpin);
    drop(rpin);

    // Release removes the allocation and retires outside the lock without OS free/decommit.
    *alloc
        .on_retire_query_kernel
        .lock()
        .unwrap_or_else(|e| e.into_inner()) = Some(Arc::clone(&kernel));
    assert!(kernel.virtual_free(base, 0, MEM_RELEASE));
    assert_eq!(get_last_error(), ERROR_SUCCESS);
    assert_eq!(alloc.retired_count(), 1);
    assert!(kernel.query_virtual_allocation(base).is_none());

    // Zero HostMemory mutations happened on the ExternalGpuHeap reservation.
    assert_eq!(spy.commit_calls.load(Ordering::SeqCst), 0);
    assert_eq!(spy.decommit_calls.load(Ordering::SeqCst), 0);
    assert_eq!(spy.protect_calls.load(Ordering::SeqCst), 0);
    assert_eq!(spy.free_calls.load(Ordering::SeqCst), 0);
}

#[test]
fn va_above_40bit_is_rejected_retired_and_falls_back() {
    let (_dir, kernel, _spy) = make_kernel_with_spy();
    let alloc = StubGpuHeapAllocator::new(GUEST_VA_LIMIT_40BIT - ALLOCATION_GRANULARITY as u64);
    kernel.set_gpu_heap_allocator(Arc::clone(&alloc) as Arc<dyn GuestGpuHeapAllocator>);

    let xmem_valloc = resolve_xmem_virtual_alloc();

    let _guard = KernelContext::enter(&kernel);
    let size = 2 * ALLOCATION_GRANULARITY;
    // SAFETY: test passes null base and valid flags/protection inside active KernelContext.
    let ptr = unsafe {
        xmem_valloc(
            std::ptr::null_mut(),
            size,
            MEM_GRAPHICS | MEM_RESERVE | MEM_COMMIT,
            0,
            PAGE_READWRITE,
        )
    };
    assert!(!ptr.is_null());
    // Over-ceiling slab was immediately retired and allocation fell back to OS memory.
    assert_eq!(alloc.retired_count(), 1);
    let info = kernel
        .query_virtual_allocation(ptr as usize)
        .expect("fallback allocation tracked");
    assert!(!info.is_gpu_coherent);
    assert_eq!(info.origin, VirtualAllocationOrigin::XMemVirtualAlloc);
    assert!(kernel.virtual_free(ptr as usize, 0, MEM_RELEASE));
}

#[test]
fn mem_graphics_routes_to_gpu_heap_while_mem_physical_stays_physical() {
    let (_dir, kernel, _spy) = make_kernel_with_spy();
    let alloc = StubGpuHeapAllocator::new(0x6000_0000);
    kernel.set_gpu_heap_allocator(Arc::clone(&alloc) as Arc<dyn GuestGpuHeapAllocator>);

    let xmem_valloc = resolve_xmem_virtual_alloc();

    let _guard = KernelContext::enter(&kernel);
    let size = 2 * ALLOCATION_GRANULARITY;

    // MEM_GRAPHICS without MEM_PHYSICAL routes to ExternalGpuHeap.
    // SAFETY: test passes valid arguments inside active KernelContext.
    let gfx = unsafe {
        xmem_valloc(
            std::ptr::null_mut(),
            size,
            MEM_GRAPHICS | MEM_RESERVE | MEM_COMMIT,
            0,
            PAGE_READWRITE,
        )
    } as usize;
    assert_eq!(gfx, 0x6000_0000);
    let gfx_info = kernel.query_virtual_allocation(gfx).unwrap();
    assert!(gfx_info.is_gpu_coherent);
    assert!(!gfx_info.is_physical);
    assert_eq!(gfx_info.origin, VirtualAllocationOrigin::XMemGraphics);

    // MEM_PHYSICAL stays on virtual_alloc_physical even with MEM_GRAPHICS set.
    // SAFETY: test passes valid arguments inside active KernelContext.
    let phys = unsafe {
        xmem_valloc(
            std::ptr::null_mut(),
            size,
            MEM_GRAPHICS | MEM_PHYSICAL | MEM_RESERVE,
            0,
            PAGE_READWRITE,
        )
    } as usize;
    assert_ne!(phys, 0);
    let phys_info = kernel.query_virtual_allocation(phys).unwrap();
    assert!(phys_info.is_physical);
    assert!(!phys_info.is_gpu_coherent);
    assert_eq!(phys_info.origin, VirtualAllocationOrigin::MemPhysical);

    assert!(kernel.virtual_free(phys, 0, MEM_RELEASE));

    // MEM_GRAPHICS | MEM_PHYSICAL | MEM_RESERVE | MEM_COMMIT must never route to ExternalGpuHeap.
    // SAFETY: test passes valid arguments inside active KernelContext.
    let phys_commit = unsafe {
        xmem_valloc(
            std::ptr::null_mut(),
            size,
            MEM_GRAPHICS | MEM_PHYSICAL | MEM_RESERVE | MEM_COMMIT,
            0,
            PAGE_READWRITE,
        )
    } as usize;
    assert_ne!(phys_commit, 0);
    let phys_commit_info = kernel.query_virtual_allocation(phys_commit).unwrap();
    assert!(!phys_commit_info.is_gpu_coherent);
    assert_ne!(
        phys_commit_info.origin,
        VirtualAllocationOrigin::XMemGraphics
    );
    assert!(kernel.virtual_free(phys_commit, 0, MEM_RELEASE));

    // Reserve-only MEM_GRAPHICS (no MEM_COMMIT) stays on OS virtual memory so VirtualQuery
    // reports MEM_RESERVE accurately until MEM_COMMIT.
    // SAFETY: test passes valid arguments inside active KernelContext.
    let gfx_reserve = unsafe {
        xmem_valloc(
            std::ptr::null_mut(),
            size,
            MEM_GRAPHICS | MEM_RESERVE,
            0,
            PAGE_READWRITE,
        )
    } as usize;
    assert_ne!(gfx_reserve, 0);
    let gfx_reserve_info = kernel.query_virtual_allocation(gfx_reserve).unwrap();
    assert!(!gfx_reserve_info.is_gpu_coherent);
    assert!(!gfx_reserve_info.committed);
    assert_eq!(
        gfx_reserve_info.origin,
        VirtualAllocationOrigin::XMemVirtualAlloc
    );
    assert!(kernel.virtual_free(gfx_reserve, 0, MEM_RELEASE));

    // Dropping KernelContext retires the still-live `gfx` slab exactly once.
    drop(_guard);
    drop(kernel);
    assert_eq!(alloc.retired_count(), 1);
}

#[test]
fn rebar_eligibility_mode_parse_and_routing() {
    use crate::gamecore::xmem_virtual_alloc_stats;
    use crate::kernel::RebarEligibilityMode;

    const MEM_LARGE_PAGES: u32 = 0x2000_0000;
    const MEM_TITLE: u32 = 0x4000_0000;
    const MEM_4MB_PAGES: u32 = 0x8000_0000;

    assert_eq!(
        RebarEligibilityMode::parse("graphics"),
        Some(RebarEligibilityMode::Graphics)
    );
    assert_eq!(
        RebarEligibilityMode::parse(" WIDE "),
        Some(RebarEligibilityMode::Wide)
    );
    assert_eq!(
        RebarEligibilityMode::parse("All"),
        Some(RebarEligibilityMode::All)
    );
    assert_eq!(RebarEligibilityMode::parse("unknown"), None);
    assert_eq!(RebarEligibilityMode::Graphics.as_str(), "graphics");
    assert_eq!(RebarEligibilityMode::Wide.as_str(), "wide");
    assert_eq!(RebarEligibilityMode::All.as_str(), "all");
    assert_eq!(
        RebarEligibilityMode::from_u8(99),
        RebarEligibilityMode::Graphics
    );

    let xmem_valloc = resolve_xmem_virtual_alloc();
    let size = 2 * ALLOCATION_GRANULARITY;

    // Graphics mode (default): plain commit and console hints do NOT enter virtual_alloc_graphics.
    {
        let (_dir, kernel, _spy) = make_kernel_with_spy();
        let alloc = StubGpuHeapAllocator::new(0x7000_0000);
        kernel.set_gpu_heap_allocator(Arc::clone(&alloc) as Arc<dyn GuestGpuHeapAllocator>);
        assert_eq!(
            kernel.rebar_eligibility_mode(),
            RebarEligibilityMode::Graphics
        );
        let _guard = KernelContext::enter(&kernel);

        let before = xmem_virtual_alloc_stats();
        // Zero-size call must be ignored by telemetry.
        // SAFETY: valid test call inside active KernelContext.
        let zero = unsafe {
            xmem_valloc(
                std::ptr::null_mut(),
                0,
                MEM_RESERVE | MEM_COMMIT,
                0,
                PAGE_READWRITE,
            )
        };
        assert!(zero.is_null());

        // Plain commit -> OS virtual memory in Graphics mode.
        // SAFETY: valid test call inside active KernelContext.
        let plain = unsafe {
            xmem_valloc(
                std::ptr::null_mut(),
                size,
                MEM_RESERVE | MEM_COMMIT,
                0,
                PAGE_READWRITE,
            )
        } as usize;
        assert_ne!(plain, 0);
        assert_ne!(plain, 0x7000_0000);
        assert!(kernel.virtual_free(plain, 0, MEM_RELEASE));

        // Console hint without MEM_GRAPHICS -> OS virtual memory in Graphics mode.
        // SAFETY: valid test call inside active KernelContext.
        let large = unsafe {
            xmem_valloc(
                std::ptr::null_mut(),
                size,
                MEM_LARGE_PAGES | MEM_RESERVE | MEM_COMMIT,
                0,
                PAGE_READWRITE,
            )
        } as usize;
        assert_ne!(large, 0);
        assert_ne!(large, 0x7000_0000);
        assert!(kernel.virtual_free(large, 0, MEM_RELEASE));

        let delta = xmem_virtual_alloc_stats().saturating_sub(before);
        assert!(delta.total_calls >= 2);
        assert!(delta.mem_large_pages_calls >= 1);
        assert!(delta.commit_plain_calls >= 2);
        assert_eq!(delta.rebar_eligible_calls, 0);
        assert_eq!(alloc.alloc_count(), 0);
    }

    // Wide mode: console hints (LARGE_PAGES, 4MB_PAGES, TITLE) enter virtual_alloc_graphics;
    // plain commit does not.
    {
        let (_dir, kernel, _spy) = make_kernel_with_spy();
        let alloc = StubGpuHeapAllocator::new(0x7100_0000);
        kernel.set_gpu_heap_allocator(Arc::clone(&alloc) as Arc<dyn GuestGpuHeapAllocator>);
        kernel.set_rebar_eligibility_mode(RebarEligibilityMode::Wide);
        let _guard = KernelContext::enter(&kernel);

        let before = xmem_virtual_alloc_stats();
        for (i, flag) in [MEM_LARGE_PAGES, MEM_4MB_PAGES, MEM_TITLE]
            .into_iter()
            .enumerate()
        {
            // SAFETY: valid test call inside active KernelContext.
            let ptr = unsafe {
                xmem_valloc(
                    std::ptr::null_mut(),
                    size,
                    flag | MEM_RESERVE | MEM_COMMIT,
                    0,
                    PAGE_READWRITE,
                )
            } as usize;
            assert_eq!(ptr, 0x7100_0000 + i * (size + ALLOCATION_GRANULARITY));
            let info = kernel.query_virtual_allocation(ptr).unwrap();
            assert!(info.is_gpu_coherent);
            assert!(kernel.virtual_free(ptr, 0, MEM_RELEASE));
        }

        // Plain commit stays on OS memory in Wide mode.
        // SAFETY: valid test call inside active KernelContext.
        let plain = unsafe {
            xmem_valloc(
                std::ptr::null_mut(),
                size,
                MEM_RESERVE | MEM_COMMIT,
                0,
                PAGE_READWRITE,
            )
        } as usize;
        assert!(
            !kernel
                .query_virtual_allocation(plain)
                .unwrap()
                .is_gpu_coherent
        );
        assert!(kernel.virtual_free(plain, 0, MEM_RELEASE));

        let delta = xmem_virtual_alloc_stats().saturating_sub(before);
        assert!(delta.mem_large_pages_calls >= 1);
        assert!(delta.mem_4mb_pages_calls >= 1);
        assert!(delta.mem_title_calls >= 1);
        assert!(delta.rebar_eligible_calls >= 3);
        assert_eq!(alloc.alloc_count(), 3);
    }

    // All mode: plain commit enters virtual_alloc_graphics, while MEM_PHYSICAL, reserve-only,
    // and preferred != 0 are still excluded.
    {
        let (_dir, kernel, _spy) = make_kernel_with_spy();
        let alloc = StubGpuHeapAllocator::new(0x7500_0000);
        kernel.set_gpu_heap_allocator(Arc::clone(&alloc) as Arc<dyn GuestGpuHeapAllocator>);
        kernel.set_rebar_eligibility_mode(RebarEligibilityMode::All);
        let _guard = KernelContext::enter(&kernel);

        let before = xmem_virtual_alloc_stats();

        // Plain commit -> ExternalGpuHeap.
        // SAFETY: valid test call inside active KernelContext.
        let plain = unsafe {
            xmem_valloc(
                std::ptr::null_mut(),
                size,
                MEM_RESERVE | MEM_COMMIT,
                0,
                PAGE_READWRITE,
            )
        } as usize;
        assert_eq!(plain, 0x7500_0000);
        assert!(
            kernel
                .query_virtual_allocation(plain)
                .unwrap()
                .is_gpu_coherent
        );
        assert!(kernel.virtual_free(plain, 0, MEM_RELEASE));

        // Reserve-only -> OS memory.
        // SAFETY: valid test call inside active KernelContext.
        let reserve =
            unsafe { xmem_valloc(std::ptr::null_mut(), size, MEM_RESERVE, 0, PAGE_READWRITE) }
                as usize;
        assert!(
            !kernel
                .query_virtual_allocation(reserve)
                .unwrap()
                .is_gpu_coherent
        );
        // Commit existing reserve with preferred != 0 -> OS memory.
        // SAFETY: valid test call inside active KernelContext.
        let committed_pref = unsafe {
            xmem_valloc(
                reserve as *mut std::ffi::c_void,
                size,
                MEM_COMMIT,
                0,
                PAGE_READWRITE,
            )
        } as usize;
        assert_eq!(committed_pref, reserve);
        assert!(kernel.virtual_free(reserve, 0, MEM_RELEASE));

        // MEM_PHYSICAL reserve-only -> physical path.
        // SAFETY: valid test call inside active KernelContext.
        let phys = unsafe {
            xmem_valloc(
                std::ptr::null_mut(),
                size,
                MEM_PHYSICAL | MEM_RESERVE,
                0,
                PAGE_READWRITE,
            )
        } as usize;
        assert!(kernel.query_virtual_allocation(phys).unwrap().is_physical);
        assert!(kernel.virtual_free(phys, 0, MEM_RELEASE));

        // MEM_PHYSICAL | MEM_COMMIT -> excluded from ExternalGpuHeap.
        // SAFETY: valid test call inside active KernelContext.
        let phys_commit = unsafe {
            xmem_valloc(
                std::ptr::null_mut(),
                size,
                MEM_PHYSICAL | MEM_RESERVE | MEM_COMMIT,
                0,
                PAGE_READWRITE,
            )
        } as usize;
        assert!(
            !kernel
                .query_virtual_allocation(phys_commit)
                .unwrap()
                .is_gpu_coherent
        );
        assert!(kernel.virtual_free(phys_commit, 0, MEM_RELEASE));

        let delta = xmem_virtual_alloc_stats().saturating_sub(before);
        assert!(delta.commit_plain_calls >= 1);
        assert!(delta.reserve_only_calls >= 1);
        assert!(delta.preferred_nonzero_calls >= 1);
        assert!(delta.mem_physical_calls >= 2);
        assert!(delta.rebar_eligible_calls >= 1);
        assert_eq!(alloc.alloc_count(), 1);
    }
}
