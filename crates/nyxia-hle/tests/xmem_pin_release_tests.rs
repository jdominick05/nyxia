//! The title's map and unmap calls on pages that are pinned, and on two reservations in a row.

use std::ffi::c_void;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use nyxia_hle::kernel::{GuestPinReleaser, KernelContext, MEM_RELEASE, VirtualRangePin};
use nyxia_hle::{KernelGuard, nyxia_guest_fn_ptr, register_gamecore_exports};
use nyxia_os::{default_clock, default_memory};
use nyxia_vfs::{LooseDirVfs, TitleVfs};

const PAGE: usize = 64 * 1024;
const MEM_RESERVE: u32 = 0x2000;
const MEM_PHYSICAL: u32 = 0x0040_0000;
const PAGE_NOACCESS: u32 = 0x01;

struct TempDir(PathBuf);

impl TempDir {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let dir = std::env::temp_dir().join(format!(
            "nyxia-hle-pin-release-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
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

type ValloFn =
    nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, usize, u32, u64, u32) -> *mut c_void);
type MapFn =
    nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, usize, *const u64) -> *mut c_void);
type ScatterFn =
    nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*const *mut c_void, usize, *const u64) -> i32);

struct Title {
    ctx: Arc<KernelContext>,
    valloc: ValloFn,
    map: MapFn,
    scatter: ScatterFn,
    pfns: [u64; 4],
    _guard: KernelGuard,
    _temp: TempDir,
}

fn title() -> Title {
    let temp = TempDir::new();
    let vfs: Arc<dyn TitleVfs> = Arc::new(LooseDirVfs::open(&temp.0).unwrap());
    let ctx = KernelContext::new(vfs, Arc::from(default_memory()), Arc::from(default_clock()));
    let guard = KernelContext::enter(&ctx);
    let mut exports = nyxia_hle::ExportRegistry::new();
    register_gamecore_exports(&mut exports);
    let resolve = |name: &str| {
        exports
            .resolve(
                "xmem.dll",
                &nyxia_hle::pe::ImportSymbol::Name {
                    name: name.to_string(),
                    hint: 0,
                },
            )
            .unwrap_or_else(|| panic!("missing xmem!{name}"))
    };
    let alloc: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(u32, *mut u64, *mut u64) -> i32) =
        unsafe { std::mem::transmute(resolve("XMemAllocatePhysicalPages")) };
    let mut count = 4u64;
    let mut pfns = [0u64; 4];
    // SAFETY: valid writable pointers for four pages.
    assert_eq!(unsafe { alloc(0, &mut count, pfns.as_mut_ptr()) }, 1);
    // SAFETY: the exports have these signatures.
    let (valloc, map, scatter) = unsafe {
        (
            std::mem::transmute::<_, ValloFn>(resolve("XMemVirtualAlloc")),
            std::mem::transmute::<_, MapFn>(resolve("XMemMapPhysicalPages")),
            std::mem::transmute::<_, ScatterFn>(resolve("XMemMapPhysicalPagesScatter")),
        )
    };
    Title {
        ctx,
        valloc,
        map,
        scatter,
        pfns,
        _guard: guard,
        _temp: temp,
    }
}

impl Title {
    fn reserve(&self, at: usize, pages: usize) -> usize {
        // SAFETY: a reservation of physical pages; `at` is 0 or a free address.
        let va = unsafe {
            (self.valloc)(
                at as *mut c_void,
                pages * PAGE,
                MEM_RESERVE | MEM_PHYSICAL,
                0,
                PAGE_NOACCESS,
            )
        };
        assert!(!va.is_null(), "reserve {pages} pages at {at:#x}");
        va as usize
    }

    fn reserve_regular(&self, at: usize, pages: usize) -> usize {
        // SAFETY: a regular virtual reservation; `at` is 0 or a free address.
        let va = unsafe {
            (self.valloc)(
                at as *mut c_void,
                pages * PAGE,
                MEM_RESERVE,
                0,
                PAGE_NOACCESS,
            )
        };
        assert!(!va.is_null(), "reserve regular {pages} pages at {at:#x}");
        va as usize
    }

    /// Four reserved pages with the four physical pages mapped into them.
    fn mapped(&self) -> usize {
        let va = self.reserve(0, 4);
        // SAFETY: four reserved pages and four page numbers.
        let got = unsafe { (self.map)(va as *mut c_void, 4, self.pfns.as_ptr()) };
        assert_eq!(got as usize, va);
        va
    }

    fn unmap(&self, pages: &[usize]) -> i32 {
        let addresses: Vec<*mut c_void> = pages.iter().map(|&va| va as *mut c_void).collect();
        // SAFETY: the list holds `pages.len()` addresses.
        unsafe { (self.scatter)(addresses.as_ptr(), addresses.len(), std::ptr::null()) }
    }

    fn is_mapped(&self, va: usize) -> bool {
        self.ctx.pin_virtual_range(va, PAGE).is_some()
    }

    /// Reserve two adjacent 2-page reservations (`[low, low + 2*PAGE)` physical, followed by
    /// `[low + 2*PAGE, low + 4*PAGE)` physical or regular), freeing any probe that does not land
    /// side by side.
    ///
    /// First reserving and releasing a 4-page block carves a verified 4-page hole strictly below
    /// the 40-bit guest VA ceiling so the second half cannot collide with the ceiling or a live
    /// preceding reservation on downward-stepping allocators (64-bit Linux).
    fn reserve_pair(&self, second_physical: bool, expect_msg: &str) -> usize {
        (0..64)
            .find_map(|_| {
                let whole = self.reserve(0, 4);
                assert!(
                    self.ctx.virtual_free(whole, 0, MEM_RELEASE),
                    "release 4-page probe reservation at {whole:#x}"
                );
                let low = self.reserve(whole, 2);
                if low != whole {
                    assert!(self.ctx.virtual_free(low, 0, MEM_RELEASE));
                    return None;
                }
                let high = if second_physical {
                    self.reserve(low + 2 * PAGE, 2)
                } else {
                    self.reserve_regular(low + 2 * PAGE, 2)
                };
                if high == low + 2 * PAGE {
                    Some(low)
                } else {
                    assert!(self.ctx.virtual_free(high, 0, MEM_RELEASE));
                    assert!(self.ctx.virtual_free(low, 0, MEM_RELEASE));
                    None
                }
            })
            .expect(expect_msg)
    }
}

/// An owner of one import that lets it go when asked for the `on_call`th time.
fn owner(title: &Title, va: usize, on_call: usize) -> (Arc<AtomicUsize>, GuestPinReleaser) {
    let pin = title
        .ctx
        .pin_virtual_range_for_import(va, PAGE)
        .expect("pin for the import");
    let pin: Mutex<Option<VirtualRangePin>> = Mutex::new(Some(pin));
    let calls = Arc::new(AtomicUsize::new(0));
    let asked = Arc::clone(&calls);
    let ctx = Arc::downgrade(&title.ctx);
    let releaser: GuestPinReleaser = Arc::new(move |ranges, _| {
        assert!(
            ranges
                .iter()
                .any(|&(start, end)| start <= va as u64 && (va as u64) < end)
        );
        // The pages stay while the import is held.
        let ctx = ctx.upgrade().expect("the kernel");
        let mut held = pin.lock().unwrap();
        if held.is_some() {
            assert!(ctx.pin_virtual_range(va, PAGE).is_some());
        }
        if asked.fetch_add(1, Ordering::SeqCst) + 1 >= on_call && held.take().is_some() {
            return vec![(va as u64, PAGE as u64)];
        }
        Vec::new()
    });
    title.ctx.add_guest_pin_releaser(Arc::downgrade(&releaser));
    (calls, releaser)
}

#[test]
fn an_unmap_lets_go_of_an_import_and_then_unmaps() {
    let title = title();
    let va = title.mapped();
    let (calls, _releaser) = owner(&title, va + PAGE, 1);
    assert_eq!(title.unmap(&[va, va + PAGE, va + 2 * PAGE]), 1);
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert!(!title.is_mapped(va + PAGE));
    assert!(title.is_mapped(va + 3 * PAGE));
    let counted = title.ctx.guest_memory_ledger().snapshot();
    assert_eq!(counted.remap_released_imports, 1);
    assert_eq!(counted.remap_pin_refusals, 0);
}

#[test]
fn an_import_that_work_still_reads_is_waited_for() {
    let title = title();
    let va = title.mapped();
    let (calls, _releaser) = owner(&title, va, 5);
    assert_eq!(title.unmap(&[va]), 1);
    assert_eq!(calls.load(Ordering::SeqCst), 5);
    assert!(!title.is_mapped(va));
}

#[test]
fn a_call_with_a_page_that_stays_pinned_changes_nothing() {
    let title = title();
    let va = title.mapped();
    let _held = title
        .ctx
        .pin_virtual_range(va + 2 * PAGE, PAGE)
        .expect("a host pin");
    // Two runs: the first could be unmapped by itself.
    assert_eq!(title.unmap(&[va, va + 2 * PAGE]), 0);
    assert!(title.is_mapped(va));
    assert!(title.is_mapped(va + 2 * PAGE));
    assert_eq!(
        title
            .ctx
            .guest_memory_ledger()
            .snapshot()
            .remap_pin_refusals,
        1
    );
}

#[test]
fn a_short_host_pin_is_waited_for() {
    let title = title();
    let va = title.mapped();
    let held = title.ctx.pin_virtual_range(va, PAGE).expect("a host pin");
    let other = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(30));
        drop(held);
    });
    assert_eq!(title.unmap(&[va]), 1);
    other.join().unwrap();
    assert!(!title.is_mapped(va));
}

#[test]
fn a_run_over_two_reservations_is_split_where_they_meet() {
    let title = title();
    let low = title.reserve_pair(true, "two reservations in a row");
    assert_eq!(
        title
            .ctx
            .query_virtual_allocation(low)
            .expect("first reservation")
            .allocation_base,
        low
    );
    assert_eq!(
        title
            .ctx
            .query_virtual_allocation(low + 2 * PAGE)
            .expect("second reservation")
            .allocation_base,
        low + 2 * PAGE
    );
    // SAFETY: four reserved pages in a row and four page numbers.
    let got = unsafe { (title.map)(low as *mut c_void, 4, title.pfns.as_ptr()) };
    assert_eq!(got as usize, low);
    for page in 0..4 {
        // SAFETY: the page was just mapped.
        unsafe { std::ptr::write_volatile((low + page * PAGE) as *mut u8, page as u8 + 1) };
    }
    let pages = [low, low + PAGE, low + 2 * PAGE, low + 3 * PAGE];
    assert_eq!(title.unmap(&pages), 1);
    assert!(pages.iter().all(|&va| !title.is_mapped(va)));
    let addresses: Vec<*mut c_void> = pages.iter().map(|&va| va as *mut c_void).collect();
    // SAFETY: four addresses and four page numbers.
    assert_eq!(
        unsafe { (title.scatter)(addresses.as_ptr(), 4, title.pfns.as_ptr()) },
        1
    );
    for page in 0..4 {
        // SAFETY: the page was mapped again.
        let got = unsafe { std::ptr::read_volatile((low + page * PAGE) as *const u8) };
        assert_eq!(got, page as u8 + 1);
    }
}

#[test]
fn a_reimport_between_eviction_and_change_is_caught_and_evicted_again() {
    let title = title();
    let va = title.mapped();
    let pin: Mutex<Option<VirtualRangePin>> = Mutex::new(Some(
        title
            .ctx
            .pin_virtual_range_for_import(va, PAGE)
            .expect("initial import pin"),
    ));
    let calls = Arc::new(AtomicUsize::new(0));
    let asked = Arc::clone(&calls);
    let ctx = Arc::downgrade(&title.ctx);
    let releaser: GuestPinReleaser = Arc::new(move |_, _| {
        let mut held = pin.lock().unwrap();
        let n = asked.fetch_add(1, Ordering::AcqRel) + 1;
        if held.take().is_none() {
            return Vec::new();
        }
        if n == 1 {
            // Simulate a D3D12 thread re-importing the range right after the first eviction.
            let fresh = ctx
                .upgrade()
                .expect("kernel")
                .pin_virtual_range_for_import(va, PAGE)
                .expect("re-import succeeds while page stays mapped");
            *held = Some(fresh);
        }
        vec![(va as u64, PAGE as u64)]
    });
    title.ctx.add_guest_pin_releaser(Arc::downgrade(&releaser));

    assert_eq!(title.unmap(&[va]), 1);
    assert_eq!(calls.load(Ordering::Acquire), 2);
    assert!(!title.is_mapped(va));
    let snap = title.ctx.guest_memory_ledger().snapshot();
    assert_eq!(snap.remap_released_imports, 2);
    assert_eq!(snap.remap_pin_refusals, 0);
}

#[test]
fn two_threads_mapping_overlapping_ranges_concurrently_stay_consistent() {
    let title = title();
    let va = title.mapped();
    for (idx, marker) in [0x11u8, 0x22, 0x33, 0x44].into_iter().enumerate() {
        // SAFETY: page `idx` is mapped.
        unsafe { std::ptr::write_volatile((va + idx * PAGE) as *mut u8, marker) };
    }
    let (_calls, _releaser) = owner(&title, va + PAGE, 1);
    let barrier = nyxia_os::test_wait::BoundedBarrier::new(2);
    let ctx_a = Arc::clone(&title.ctx);
    let ctx_b = Arc::clone(&title.ctx);
    let map_fn = title.map;
    let pfns_a = [title.pfns[0], title.pfns[1]];
    let pfns_b = [title.pfns[2], title.pfns[3]];

    std::thread::scope(|s| {
        let _abort = barrier.abort_guard();
        let b1 = Arc::clone(&barrier);
        let t1 = s.spawn(move || {
            let _guard = KernelContext::enter(&ctx_a);
            b1.wait("overlapping map thread A");
            // SAFETY: two reserved physical pages and two valid PFNs.
            let got = unsafe { (map_fn)(va as *mut c_void, 2, pfns_a.as_ptr()) };
            assert_eq!(got as usize, va);
        });
        let b2 = Arc::clone(&barrier);
        let t2 = s.spawn(move || {
            let _guard = KernelContext::enter(&ctx_b);
            b2.wait("overlapping map thread B");
            // SAFETY: two reserved physical pages and two valid PFNs.
            let got = unsafe { (map_fn)((va + PAGE) as *mut c_void, 2, pfns_b.as_ptr()) };
            assert_eq!(got as usize, va + PAGE);
        });
        t1.join().unwrap();
        t2.join().unwrap();
    });

    // Every page in the overlapping span stays validly mapped to one of the two threads' PFNs.
    for page in 0..3 {
        let _pin = title
            .ctx
            .pin_virtual_range(va + page * PAGE, PAGE)
            .expect("mapped after concurrent overlapping maps");
    }
    // SAFETY: pages 0..3 are verified mapped above.
    let p0 = unsafe { std::ptr::read_volatile(va as *const u8) };
    let p1 = unsafe { std::ptr::read_volatile((va + PAGE) as *const u8) };
    let p2 = unsafe { std::ptr::read_volatile((va + 2 * PAGE) as *const u8) };
    assert_eq!(p0, 0x11);
    assert!(p1 == 0x22 || p1 == 0x33, "unexpected overlap byte {p1:#x}");
    assert_eq!(p2, 0x44);
}

#[test]
fn a_range_spanning_physical_and_non_physical_reservations_changes_nothing() {
    let title = title();
    let low = title.reserve_pair(
        false,
        "physical reservation followed by a regular reservation",
    );
    assert_eq!(
        title
            .ctx
            .query_virtual_allocation(low)
            .expect("physical reservation")
            .allocation_base,
        low
    );
    assert_eq!(
        title
            .ctx
            .query_virtual_allocation(low + 2 * PAGE)
            .expect("regular reservation")
            .allocation_base,
        low + 2 * PAGE
    );
    // SAFETY: two physical pages at `low` and two PFNs.
    let got = unsafe { (title.map)(low as *mut c_void, 2, title.pfns.as_ptr()) };
    assert_eq!(got as usize, low);
    // SAFETY: pages 0 and 1 are mapped.
    unsafe {
        std::ptr::write_volatile(low as *mut u8, 0xA1);
        std::ptr::write_volatile((low + PAGE) as *mut u8, 0xB2);
    }

    // Unmapping across the physical/non-physical boundary must fail and leave `low` mapped.
    // SAFETY: `low` is valid for 4 reserved pages; NULL page array requests unmap.
    let unmap_res = unsafe { (title.map)(low as *mut c_void, 4, std::ptr::null()) };
    assert!(unmap_res.is_null());
    assert!(title.is_mapped(low));
    assert!(title.is_mapped(low + PAGE));

    // Mapping across the physical/non-physical boundary must also fail and leave `low` intact.
    // SAFETY: four PFNs supplied.
    let map_res = unsafe { (title.map)(low as *mut c_void, 4, title.pfns.as_ptr()) };
    assert!(map_res.is_null());
    assert!(title.is_mapped(low));
    assert!(title.is_mapped(low + PAGE));
    // SAFETY: pages 0 and 1 remained mapped with their original contents.
    unsafe {
        assert_eq!(std::ptr::read_volatile(low as *const u8), 0xA1);
        assert_eq!(std::ptr::read_volatile((low + PAGE) as *const u8), 0xB2);
    }
}
