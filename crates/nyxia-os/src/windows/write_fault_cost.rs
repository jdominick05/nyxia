//! What it costs to learn of writes to a physical-section mapping by protecting its pages: the
//! first write to a protected page, from one and from several threads, and protecting pages
//! again.
//!
//! Run with `cargo test --release -p nyxia-os --lib write_fault_cost -- --ignored --nocapture`.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier};
use std::time::Instant;

use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};

use super::WindowsMemory;
use super::write_fault::{AddVectoredExceptionHandler, ExceptionPointers};
use crate::memory::{HostMemory, MemoryProtection, PhysicalMapping, VirtualRegion};
use crate::physical::PhysicalSection;

/// Pages of the mapping: 40 MiB, the order of a large descriptor heap.
const PAGES: usize = 10_240;

const EXCEPTION_ACCESS_VIOLATION: u32 = 0xC000_0005;
const EXCEPTION_CONTINUE_EXECUTION: i32 = -1;
const EXCEPTION_CONTINUE_SEARCH: i32 = 0;

#[link(name = "kernel32")]
unsafe extern "system" {
    fn RemoveVectoredExceptionHandler(handle: *mut c_void) -> u32;
}

static BASE: AtomicUsize = AtomicUsize::new(0);
static PAGE: AtomicUsize = AtomicUsize::new(4096);
static FAULTS: AtomicU64 = AtomicU64::new(0);
static DIRTY: [AtomicBool; PAGES] = [const { AtomicBool::new(false) }; PAGES];

/// Note the written page and let the write through. No lock and no allocation.
unsafe extern "system" fn on_fault(pointers: *const ExceptionPointers) -> i32 {
    // SAFETY: the system passes a live exception record.
    let record = unsafe { &*(*pointers).record };
    if record.code != EXCEPTION_ACCESS_VIOLATION
        || record.parameters < 2
        || record.information[0] != 1
    {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let (base, page) = (BASE.load(Ordering::Acquire), PAGE.load(Ordering::Relaxed));
    let Some(offset) = record.information[1].checked_sub(base) else {
        return EXCEPTION_CONTINUE_SEARCH;
    };
    let index = offset / page;
    if base == 0 || index >= PAGES {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    DIRTY[index].store(true, Ordering::Release);
    let mut old = 0;
    // SAFETY: the page lies in the live mapping the test holds.
    let ok = unsafe {
        VirtualProtect(
            (base + index * page) as *const c_void,
            page,
            PAGE_READWRITE,
            &mut old,
        )
    };
    if ok == 0 {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    FAULTS.fetch_add(1, Ordering::Relaxed);
    EXCEPTION_CONTINUE_EXECUTION
}

struct Mapping {
    memory: WindowsMemory,
    region: VirtualRegion,
    page: usize,
}

impl Mapping {
    fn write(&self, page: usize) {
        // SAFETY: `page < PAGES`, inside the mapping; a protected page faults and the handler
        // lifts the protection before the write is run again.
        unsafe {
            let at = self.region.base() + page * self.page;
            (at as *mut u64).write_volatile(page as u64);
        }
    }

    fn protect(&self, first: usize, pages: usize, protection: MemoryProtection) {
        self.memory
            .protect(
                &self.region,
                first * self.page,
                pages * self.page,
                protection,
            )
            .expect("protect");
    }
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

/// Nanoseconds per written page when `threads` threads write their own pages at once, as the
/// median over the threads, and the pages the whole set completes per millisecond.
fn write_all(mapping: &Arc<Mapping>, threads: usize) -> (f64, f64) {
    let start = Arc::new(Barrier::new(threads + 1));
    let workers: Vec<_> = (0..threads)
        .map(|thread| {
            let (mapping, start) = (Arc::clone(mapping), Arc::clone(&start));
            std::thread::spawn(move || {
                start.wait();
                let began = Instant::now();
                let mut written = 0;
                for page in (thread..PAGES).step_by(threads) {
                    mapping.write(page);
                    written += 1;
                }
                began.elapsed().as_nanos() as f64 / f64::from(written)
            })
        })
        .collect();
    start.wait();
    let began = Instant::now();
    let each: Vec<f64> = workers
        .into_iter()
        .map(|worker| worker.join().expect("writer"))
        .collect();
    let all = began.elapsed().as_secs_f64() * 1e3;
    (median(each), PAGES as f64 / all)
}

#[test]
#[ignore]
fn write_fault_cost_on_a_physical_section_mapping() {
    let memory = WindowsMemory::new();
    let page = memory.page_size();
    let size = PAGES * page;
    let section = Arc::new(PhysicalSection::allocate(size).expect("section"));
    let region = memory
        .reserve_physical_at(None, size, 64 * 1024)
        .expect("reserve");
    memory
        .map_physical_runs(
            &region,
            0,
            size,
            &[PhysicalMapping {
                va_offset: 0,
                len: size,
                section,
                section_offset: 0,
            }],
        )
        .expect("map");
    PAGE.store(page, Ordering::Relaxed);
    BASE.store(region.base(), Ordering::Release);
    let mapping = Arc::new(Mapping {
        memory,
        region,
        page,
    });
    // Touch every page so that no later figure holds a first-touch fault.
    for index in 0..PAGES {
        mapping.write(index);
    }
    // SAFETY: `on_fault` matches the handler signature and is removed below.
    let handler = unsafe { AddVectoredExceptionHandler(1, on_fault) };
    assert!(!handler.is_null());

    println!("page {page} B, {PAGES} pages; times are medians of 5 rounds");
    for threads in [1, 2, 4, 8] {
        let mut plain = Vec::new();
        let mut faulting = Vec::new();
        let mut rates = Vec::new();
        for _ in 0..5 {
            plain.push(write_all(&mapping, threads).0);
            mapping.protect(0, PAGES, MemoryProtection::ReadOnly);
            let before = FAULTS.load(Ordering::Relaxed);
            let (each, rate) = write_all(&mapping, threads);
            assert_eq!(FAULTS.load(Ordering::Relaxed) - before, PAGES as u64);
            faulting.push(each);
            rates.push(rate);
        }
        let (plain, faulting) = (median(plain), median(faulting));
        println!(
            "{threads} thread(s): first write to a protected page {:.2} us (unprotected {:.3} \
             us), {:.0} faults per ms in all",
            faulting / 1e3,
            plain / 1e3,
            median(rates),
        );
    }

    for pages in [10usize, 100, 1000] {
        let (mut together, mut apart) = (Vec::new(), Vec::new());
        for _ in 0..50 {
            // Neighbouring pages, protected by one call.
            mapping.protect(0, pages, MemoryProtection::ReadOnly);
            for index in 0..pages {
                mapping.write(index);
            }
            let began = Instant::now();
            mapping.protect(0, pages, MemoryProtection::ReadOnly);
            together.push(began.elapsed().as_nanos() as f64 / 1e3);
            mapping.protect(0, pages, MemoryProtection::ReadWrite);
            // Every second page, one call each.
            for index in 0..pages {
                mapping.protect(2 * index, 1, MemoryProtection::ReadOnly);
                mapping.write(2 * index);
            }
            let began = Instant::now();
            for index in 0..pages {
                mapping.protect(2 * index, 1, MemoryProtection::ReadOnly);
            }
            apart.push(began.elapsed().as_nanos() as f64 / 1e3);
            mapping.protect(0, 2 * pages, MemoryProtection::ReadWrite);
        }
        println!(
            "protect {pages} written pages again: {:.1} us as one range, {:.1} us one by one",
            median(together),
            median(apart),
        );
    }

    // SAFETY: `handler` came from `AddVectoredExceptionHandler`.
    unsafe { RemoveVectoredExceptionHandler(handler) };
    BASE.store(0, Ordering::Release);
    let mapping = Arc::into_inner(mapping).expect("writers are done");
    mapping
        .memory
        .unmap_physical(&mapping.region, 0, size)
        .expect("unmap");
    mapping.memory.free(mapping.region).expect("free");
}
