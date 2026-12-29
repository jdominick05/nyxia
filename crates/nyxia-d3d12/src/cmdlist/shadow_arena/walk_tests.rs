//! Missed-write tests of the coherent reconcile walk: shared runs, helper threads and writers on
//! other threads.

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier};

use gantry_host_api::command::CommandListKind;
use gantry_host_api::mock::MockHost;
use gantry_host_api::resource::{BufferDesc, BufferUsage};
use gantry_host_api::{BufferId, HostGpu};

use super::ownership::hash_page_bytes;
use super::walk::{MAX_RUN_BYTES, PARALLEL_MIN_SUBPAGES};
use super::{PromoteMode, RangeClassification, ShadowArenaEntry, ShadowArenaOwner};
use crate::cmdlist::BufferAddressRegistry;
use crate::exports::{
    GuestMemoryPin, GuestMemoryPinner, GuestVirtualAllocation, VirtualAllocationQueryCallback,
};
use crate::resource::{DeferredBufferReaper, DeviceTimeline};

const PAGE: u64 = 4096;
const PAGE_READWRITE: u32 = 0x04;
/// Pages of a slab large enough to be walked by several threads.
const PARALLEL_PAGES: u64 = 2 * PARALLEL_MIN_SUBPAGES as u64;

struct Pin;
impl GuestMemoryPin for Pin {}

/// Refuses any pin longer than `max_len`, and counts the refusals.
struct Pinner {
    max_len: Arc<AtomicUsize>,
    refused: Arc<AtomicUsize>,
}
impl GuestMemoryPinner for Pinner {
    fn pin_readable(&self, _addr: usize, size: usize) -> Option<Box<dyn GuestMemoryPin>> {
        if size > self.max_len.load(Ordering::Acquire) {
            self.refused.fetch_add(1, Ordering::AcqRel);
            return None;
        }
        Some(Box::new(Pin))
    }
}

struct Slab {
    memory: Arc<Vec<AtomicU8>>,
    /// Page reported as uncommitted, `u64::MAX` for none.
    hole: Arc<std::sync::atomic::AtomicU64>,
    /// Longest range the pinner accepts.
    max_pin: Arc<AtomicUsize>,
    refused_pins: Arc<AtomicUsize>,
    arena: Arc<ShadowArenaOwner>,
    entry: Arc<ShadowArenaEntry>,
}

impl Slab {
    /// A shadowed slab of `pages` pages with `ranges` (byte bounds) promoted.
    fn new(pages: u64, ranges: &[(u64, u64)]) -> Self {
        let size = pages * PAGE;
        let memory: Arc<Vec<AtomicU8>> =
            Arc::new((0..size).map(|i| AtomicU8::new(i as u8)).collect());
        let base = memory.as_ptr() as u64;
        let hole = Arc::new(std::sync::atomic::AtomicU64::new(u64::MAX));
        let query: VirtualAllocationQueryCallback = {
            let hole = Arc::clone(&hole);
            Arc::new(move |addr| {
                let offset = (addr as u64).checked_sub(base).filter(|&o| o < size)?;
                let hole = hole.load(Ordering::Acquire);
                let (start, end, committed) = match hole {
                    u64::MAX => (0, size, true),
                    h if offset / PAGE == h => (h * PAGE, (h + 1) * PAGE, false),
                    h if offset < h * PAGE => (0, h * PAGE, true),
                    h => ((h + 1) * PAGE, size, true),
                };
                Some(GuestVirtualAllocation {
                    allocation_base: base as usize,
                    allocation_size: size as usize,
                    region_base: (base + start) as usize,
                    region_size: (end - start) as usize,
                    committed,
                    protection: PAGE_READWRITE,
                    is_physical: false,
                })
            })
        };
        let max_pin = Arc::new(AtomicUsize::new(usize::MAX));
        let refused_pins = Arc::new(AtomicUsize::new(0));
        let pinner = Pinner {
            max_len: Arc::clone(&max_pin),
            refused: Arc::clone(&refused_pins),
        };
        let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
        let addrs = Arc::new(BufferAddressRegistry::default());
        let reaper = Arc::new(DeferredBufferReaper::with_timeline(Arc::new(
            DeviceTimeline::new(),
        )));
        let arena = Arc::new(
            ShadowArenaOwner::new(Arc::clone(&host), Arc::clone(&addrs), reaper)
                .with_guest_memory_hooks(Some(query), Some(Arc::new(pinner))),
        );
        let id: BufferId = host
            .create_buffer(&BufferDesc::new(
                size,
                BufferUsage {
                    copy_source: true,
                    copy_dest: true,
                    unordered_access: true,
                    ..BufferUsage::NONE
                },
            ))
            .expect("buffer");
        addrs.insert_uma_slab(base, size, id);
        let entry = arena.ensure_shadow(id).expect("shadow").entry;
        let list = host
            .create_command_list(CommandListKind::Compute)
            .expect("list");
        for &(start, end) in ranges {
            arena
                .promote_range_to_shadow(
                    &*host,
                    list,
                    CommandListKind::Compute,
                    id,
                    start,
                    end - start,
                    PromoteMode::FullOverwrite,
                )
                .expect("promote");
        }
        Self {
            memory,
            hole,
            max_pin,
            refused_pins,
            arena,
            entry,
        }
    }

    fn write(&self, offset: u64) {
        let byte = &self.memory[offset as usize];
        byte.store(byte.load(Ordering::Relaxed) ^ 0x80, Ordering::Release);
    }

    fn is_shadow(&self, offset: u64) -> bool {
        self.entry.classify_range(offset, offset + 1) == RangeClassification::AllShadow
    }

    /// Whether a walk has found the page of `offset` written and queued its copy.
    fn found(&self, offset: u64) -> bool {
        self.arena.has_written_copy(self.entry.slab_id, offset)
    }

    fn walk(&self) -> u64 {
        self.arena.reconcile_coherent_cpu_writes_force()
    }
}

/// One walk, ready to run, of a slab large enough for helper threads (32 MiB), for the tests of
/// the slow-frame accounting.
pub(crate) fn large_slab_walk() -> impl Fn() -> u64 {
    let slab = Slab::new(PARALLEL_PAGES, &[(0, PARALLEL_PAGES * PAGE)]);
    move || slab.walk()
}

#[test]
fn a_change_to_any_byte_of_a_page_changes_its_hash() {
    for len in [1usize, 7, 8, 9, 31, 32, 33, 63, 100, 4095, 4096] {
        let mut bytes: Vec<u8> = (0..len).map(|i| (i * 31) as u8).collect();
        let before = hash_page_bytes(&bytes);
        for i in 0..len {
            let bit = 1u8 << (i % 8);
            bytes[i] ^= bit;
            assert_ne!(hash_page_bytes(&bytes), before, "len {len} byte {i}");
            bytes[i] ^= bit;
        }
        assert_eq!(hash_page_bytes(&bytes), before);
    }
}

#[test]
fn the_next_walk_finds_a_write_to_any_tracked_page_across_runs_and_threads() {
    let run_pages = MAX_RUN_BYTES / PAGE;
    let big = PARALLEL_PAGES * PAGE;
    // One large range, then pieces that start and end inside pages.
    let odd = [
        (big + PAGE + 100, big + 3 * PAGE + 200),
        (big + 3 * PAGE + 300, big + 3 * PAGE + 400),
        (big + 5 * PAGE, big + 6 * PAGE),
    ];
    let slab = Slab::new(PARALLEL_PAGES + 8, &[(0, big), odd[0], odd[1], odd[2]]);
    assert_eq!(slab.walk(), 0);
    let written = [
        0,
        (run_pages - 1) * PAGE + 4095,
        run_pages * PAGE,
        big / 2 + 17,
        big - 1,
        odd[0].0,
        odd[0].1 - 1,
        odd[1].0,
        odd[2].0 + 9,
    ];
    for &offset in &written {
        slab.write(offset);
    }
    // Outside every range, though inside a tracked page.
    slab.write(big + 3 * PAGE + 250);
    assert_eq!(slab.walk(), written.len() as u64);
    for &offset in &written {
        assert!(
            slab.found(offset) && slab.is_shadow(offset),
            "offset {offset}"
        );
    }
    assert!(!slab.found(PAGE));
    assert_eq!(slab.walk(), 0);
}

#[test]
fn an_unreadable_page_inside_a_run_hides_only_itself() {
    let slab = Slab::new(32, &[(0, 16 * PAGE)]);
    slab.hole.store(3, Ordering::Release);
    for page in [2, 3, 4] {
        slab.write(page * PAGE);
    }
    assert_eq!(slab.walk(), 2);
    assert!(slab.found(2 * PAGE));
    assert!(!slab.found(3 * PAGE));
    assert!(slab.found(4 * PAGE));
    // The page is checked again once it can be read.
    slab.hole.store(u64::MAX, Ordering::Release);
    assert_eq!(slab.walk(), 1);
}

#[test]
fn a_run_the_pinner_refuses_whole_is_checked_page_by_page() {
    let slab = Slab::new(32, &[(0, 16 * PAGE)]);
    slab.max_pin.store(PAGE as usize, Ordering::Release);
    for page in [0, 7, 15] {
        slab.write(page * PAGE + 9);
    }
    assert_eq!(slab.walk(), 3);
    assert!(
        slab.refused_pins.load(Ordering::Acquire) > 0,
        "the walk must have asked for more than one page"
    );
    for page in 0..16 {
        assert_eq!(slab.found(page * PAGE), [0, 7, 15].contains(&page));
    }
}

#[test]
fn a_write_finished_before_a_walk_starts_is_seen_by_that_walk() {
    let slab = Slab::new(PARALLEL_PAGES, &[(0, PARALLEL_PAGES * PAGE)]);
    // Scattered over the whole slab, in an order unrelated to the walk's.
    let pages: Vec<u64> = (0..256).map(|i| (i * 4099) % PARALLEL_PAGES).collect();
    let published = AtomicUsize::new(0);
    let done = AtomicBool::new(false);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            for (i, &page) in pages.iter().enumerate() {
                slab.write(page * PAGE + 123);
                published.store(i + 1, Ordering::Release);
                if i % 16 == 15 {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
            }
            done.store(true, Ordering::Release);
        });
        loop {
            let finished = done.load(Ordering::Acquire);
            let before = published.load(Ordering::Acquire);
            slab.walk();
            for &page in &pages[..before] {
                assert!(slab.found(page * PAGE + 123), "page {page}");
            }
            if finished {
                break;
            }
        }
    });
}

#[test]
fn walks_at_the_same_time_miss_nothing_and_count_each_write_once() {
    let slab = Slab::new(PARALLEL_PAGES, &[(0, PARALLEL_PAGES * PAGE)]);
    for round in 0..8u64 {
        let pages: Vec<u64> = (0..16).map(|i| round * 16 + i * 511).collect();
        for &page in &pages {
            slab.write(page * PAGE + round);
        }
        let barrier = Barrier::new(3);
        let found: u64 = std::thread::scope(|scope| {
            let walkers: Vec<_> = (0..3)
                .map(|_| {
                    scope.spawn(|| {
                        barrier.wait();
                        let n = slab.walk();
                        // Whatever this walk returned, the writes are visible once it has.
                        for &page in &pages {
                            assert!(slab.found(page * PAGE + round), "page {page}");
                        }
                        n
                    })
                })
                .collect();
            walkers.into_iter().map(|w| w.join().expect("walker")).sum()
        });
        assert_eq!(found, pages.len() as u64, "round {round}");
    }
}
