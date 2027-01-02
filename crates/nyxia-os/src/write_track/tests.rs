//! Write tracking on real mappings. The tracker is process-wide, so the tests take turns.

use std::io::Read;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use super::*;
use crate::memory::{HostMemory, MemoryProtection, PhysicalMapping, VirtualRegion};
use crate::physical::PhysicalSection;
use crate::windows::WindowsMemory;

const PAGES: usize = 96;

fn turn() -> MutexGuard<'static, ()> {
    static TURN: Mutex<()> = Mutex::new(());
    enable();
    TURN.lock().unwrap_or_else(|p| p.into_inner())
}

/// A view of section memory, as a title's descriptor heap is.
struct Mapping {
    memory: WindowsMemory,
    region: Option<VirtualRegion>,
    section: Arc<PhysicalSection>,
    size: usize,
}

impl Mapping {
    fn new() -> Self {
        let size = PAGES * platform::page_size();
        let section = Arc::new(PhysicalSection::allocate(size).expect("section"));
        Self::of(section, size)
    }

    fn of(section: Arc<PhysicalSection>, size: usize) -> Self {
        let memory = WindowsMemory::new();
        let region = memory
            .reserve_physical_at(None, size, CHUNK)
            .expect("reserve");
        memory
            .map_physical_runs(
                &region,
                0,
                size,
                &[PhysicalMapping {
                    va_offset: 0,
                    len: size,
                    section: Arc::clone(&section),
                    section_offset: 0,
                }],
            )
            .expect("map");
        Self {
            memory,
            region: Some(region),
            section,
            size,
        }
    }

    fn region(&self) -> &VirtualRegion {
        self.region.as_ref().expect("live")
    }

    fn base(&self) -> usize {
        self.region().base()
    }

    fn word(&self, at: usize) -> &AtomicU64 {
        assert!(at + 8 <= self.size && at % 8 == 0);
        // SAFETY: inside the live mapping, aligned, and only ever accessed atomically here.
        unsafe { &*((self.base() + at) as *const AtomicU64) }
    }

    fn write(&self, page: usize, value: u64) {
        self.word(page * platform::page_size())
            .store(value, Ordering::SeqCst);
    }

    fn track(&self) -> Box<dyn TrackedWrites> {
        default_write_tracker()
            .track(self.base(), self.size)
            .expect("tracked")
    }
}

impl Drop for Mapping {
    fn drop(&mut self) {
        let region = self.region.take().expect("live");
        self.memory.free(region).expect("free");
    }
}

fn pages(list: &[Range<usize>]) -> Range<usize> {
    let page = platform::page_size();
    list.first().map_or(0..0, |first| {
        first.start / page..list.last().expect("some").end / page
    })
}

fn as_pages(list: Vec<Range<usize>>) -> Vec<Range<usize>> {
    let page = platform::page_size();
    list.into_iter()
        .map(|range| range.start / page..range.end / page)
        .collect()
}

#[test]
fn take_reports_the_pages_written_since_the_last_one() {
    let _turn = turn();
    let mapping = Mapping::new();
    let tracked = mapping.track();
    assert_eq!(tracked.take().expect("live").ranges, []);

    mapping.write(3, 1);
    mapping.write(20, 1);
    mapping.write(21, 1);
    mapping.write(3, 2);
    assert_eq!(as_pages(tracked.peek().expect("live")), [3..4, 20..22]);
    assert_eq!(
        as_pages(tracked.take().expect("live").ranges),
        [3..4, 20..22]
    );
    assert_eq!(tracked.take().expect("live").ranges, []);

    mapping.write(20, 2);
    assert_eq!(as_pages(tracked.take().expect("live").ranges), [20..21]);
}

#[test]
fn the_ends_outside_whole_pages_are_always_reported() {
    let _turn = turn();
    let mapping = Mapping::new();
    let page = platform::page_size();
    let tracked = default_write_tracker()
        .track(mapping.base() + 32, 3 * page)
        .expect("tracked");
    // From the range's start: the rest of the first page, and the start of the last.
    assert_eq!(
        tracked.take().expect("live").ranges,
        [0..page - 32, 3 * page - 32..3 * page]
    );
}

#[test]
fn no_write_is_missed_while_takes_run() {
    const WRITERS: usize = 4;
    let _turn = turn();
    let mapping = Mapping::new();
    let tracked = mapping.track();
    let page = platform::page_size();
    let mut seen = vec![0u64; PAGES];
    let done = AtomicBool::new(false);
    let mut copy = |ranges: Vec<Range<usize>>| {
        for range in ranges {
            for index in range.start / page..range.end / page {
                seen[index] = mapping.word(index * page).load(Ordering::SeqCst);
            }
        }
    };
    std::thread::scope(|scope| {
        let writers: Vec<_> = (0..WRITERS)
            .map(|writer| {
                let mapping = &mapping;
                scope.spawn(move || {
                    let mut at = writer;
                    for value in 1..20_000u64 {
                        mapping.write(at, value);
                        at = (at + WRITERS * 7) % PAGES;
                        if value % 64 == 0 {
                            std::thread::yield_now();
                        }
                    }
                })
            })
            .collect();
        let done = &done;
        scope.spawn(move || {
            for writer in writers {
                writer.join().expect("writer");
            }
            done.store(true, Ordering::SeqCst);
        });
        while !done.load(Ordering::SeqCst) {
            copy(tracked.take().expect("live").ranges);
        }
    });
    copy(tracked.take().expect("live").ranges);
    for (index, value) in seen.into_iter().enumerate() {
        assert_eq!(
            value,
            mapping.word(index * page).load(Ordering::SeqCst),
            "page {index}"
        );
    }
}

#[test]
fn a_change_of_mapping_or_protection_gives_tracking_up() {
    let _turn = turn();
    let mapping = Mapping::new();
    let page = platform::page_size();

    let tracked = mapping.track();
    mapping
        .memory
        .protect(mapping.region(), 0, page, MemoryProtection::ReadWrite)
        .expect("protect");
    assert!(tracked.take().is_none());
    // Given its protection back: no handler is needed for this write.
    assert!(platform::is_read_write(mapping.base(), mapping.size));
    drop(tracked);

    let tracked = mapping.track();
    mapping
        .memory
        .unmap_physical(mapping.region(), 0, CHUNK)
        .expect("unmap");
    assert!(tracked.take().is_none());
}

#[test]
fn a_page_with_a_second_view_is_read_every_time() {
    let _turn = turn();
    let mapping = Mapping::new();
    let pages_per_chunk = CHUNK / platform::page_size();

    // A second view that is there before tracking begins.
    let other = Mapping::of(Arc::clone(&mapping.section), CHUNK);
    let tracked = mapping.track();
    other.write(1, 7);
    assert_eq!(
        as_pages(tracked.take().expect("live").ranges),
        [0..pages_per_chunk]
    );
    drop(tracked);
    drop(other);

    // One that appears later.
    let tracked = mapping.track();
    assert_eq!(tracked.take().expect("live").ranges, []);
    let _other = Mapping::of(Arc::clone(&mapping.section), CHUNK);
    assert_eq!(
        pages(&tracked.take().expect("live").ranges),
        0..pages_per_chunk
    );
    assert_eq!(tracked.unwatched_pages(), (0, pages_per_chunk));
}

#[test]
fn a_write_through_the_section_itself_is_reported() {
    let _turn = turn();
    let mapping = Mapping::new();
    let tracked = mapping.track();
    mapping
        .section
        .write_at(CHUNK + 8, &[1, 2, 3, 4])
        .expect("write");
    let per_chunk = CHUNK / platform::page_size();
    assert_eq!(
        as_pages(tracked.take().expect("live").ranges),
        [per_chunk..2 * per_chunk]
    );
}

#[test]
fn the_kernel_writes_a_tracked_page_only_under_a_hold() {
    let _turn = turn();
    let mapping = Mapping::new();
    let page = platform::page_size();
    let path = std::env::temp_dir().join(format!("nyxia-write-track-{}", std::process::id()));
    std::fs::write(&path, vec![5u8; page]).expect("file");
    let tracked = mapping.track();
    let read = |at: usize| {
        // SAFETY: a page inside the live mapping, which nothing else accesses during the call.
        let into =
            unsafe { std::slice::from_raw_parts_mut((mapping.base() + at) as *mut u8, page) };
        std::fs::File::open(&path).expect("open").read(into)
    };

    // Without the hold the call fails: protection is not a fault the kernel can raise.
    assert!(read(4 * page).is_err());
    {
        let _writing = host_write(mapping.base() + 4 * page, page);
        assert_eq!(read(4 * page).expect("read"), page);
        assert_eq!(as_pages(tracked.take().expect("live").ranges), [4..5]);
        assert_eq!(read(4 * page).expect("held pages stay writable"), page);
    }
    assert_eq!(as_pages(tracked.take().expect("live").ranges), [4..5]);
    assert_eq!(tracked.take().expect("live").ranges, []);
    std::fs::remove_file(path).expect("remove");
}

#[test]
fn pages_a_device_was_handed_are_read_every_time() {
    let _turn = turn();
    let mapping = Mapping::new();
    let tracked = mapping.track();
    device_access(mapping.base() + CHUNK, 16);
    let per_chunk = CHUNK / platform::page_size();
    for _ in 0..2 {
        assert_eq!(
            as_pages(tracked.take().expect("live").ranges),
            [per_chunk..2 * per_chunk]
        );
    }
    drop(tracked);
    // Still known to a later range.
    let tracked = mapping.track();
    assert_eq!(tracked.unwatched_pages(), (0, per_chunk));
}

#[test]
fn a_page_written_every_time_stops_being_protected() {
    let _turn = turn();
    let mapping = Mapping::new();
    let tracked = mapping.track();
    for round in 0..u64::from(HOT_AFTER) {
        mapping.write(2, round);
        assert_eq!(as_pages(tracked.take().expect("live").ranges), [2..3]);
    }
    assert_eq!(tracked.unwatched_pages(), (1, 0));
    let before = faults();
    mapping.write(2, 99);
    assert_eq!(faults(), before);
    // Reported although untouched, until it is tried again.
    for _ in u64::from(HOT_AFTER)..COOL_EVERY {
        assert_eq!(as_pages(tracked.take().expect("live").ranges), [2..3]);
    }
    assert_eq!(tracked.unwatched_pages(), (0, 0));
    assert_eq!(tracked.take().expect("live").ranges, []);
}

#[test]
fn a_range_that_shares_pages_with_a_tracked_one_is_refused() {
    let _turn = turn();
    let mapping = Mapping::new();
    let tracker = default_write_tracker();
    // With pages left writable, the protection alone would not refuse the second one.
    device_access(mapping.base(), 16);
    let _tracked = mapping.track();
    assert!(tracker.track(mapping.base(), CHUNK).is_none());
}

#[test]
fn a_protected_page_answers_as_writable_and_is_given_back() {
    let _turn = turn();
    let mapping = Mapping::new();
    let tracked = mapping.track();
    assert!(!platform::is_read_write(mapping.base(), mapping.size));
    assert_eq!(
        crate::access::range_access(mapping.base(), mapping.size, true),
        Some(true)
    );
    drop(tracked);
    assert!(platform::is_read_write(mapping.base(), mapping.size));
    assert_eq!(tracked_until(mapping.base()), None);
}

#[test]
fn unwatched_pages_are_explained_by_what_covers_them() {
    let _turn = turn();
    let mapping = Mapping::new();
    // A second view of the first chunk, and a device on three others.
    let second = Mapping::of(Arc::clone(&mapping.section), CHUNK);
    device_access_as(
        mapping.base() + 2 * CHUNK,
        CHUNK + 16,
        DeviceUse::ClampedSlab,
    );
    device_access(mapping.base() + 5 * CHUNK, 16);
    device_access_as(mapping.base() + 5 * CHUNK, 16, DeviceUse::PlacedBuffer);
    device_access(mapping.base() + 5 * CHUNK, 16);
    let tracked = mapping.track();
    let run = |from: usize, to: usize, mapped_twice, device| Cover {
        bytes: from * CHUNK..to * CHUNK,
        mapped_twice,
        device,
    };
    assert_eq!(
        tracked.cover(),
        [
            run(0, 1, true, None),
            run(2, 4, false, Some(DeviceUse::ClampedSlab)),
            run(5, 6, false, Some(DeviceUse::PlacedBuffer)),
        ]
    );
    assert_eq!(
        tracked.cover()[1].to_string(),
        "clamped slab 128 KiB at +128 KiB"
    );
    // The second view goes; its pages stay unwatched with nothing left to name.
    drop(second);
    assert_eq!(
        tracked.cover()[0].to_string(),
        "other (cause gone) 64 KiB at +0 KiB"
    );
}

#[test]
fn a_device_hold_gives_its_pages_back_when_it_ends() {
    let _turn = turn();
    let mapping = Mapping::new();
    let tracked = mapping.track();
    let per_chunk = CHUNK / platform::page_size();
    let first = device_hold(mapping.base() + CHUNK, 16);
    let second = device_hold(mapping.base() + CHUNK, 16);
    drop(first);
    for _ in 0..2 {
        assert_eq!(
            as_pages(tracked.take().expect("live").ranges),
            [per_chunk..2 * per_chunk]
        );
    }
    drop(second);
    // Reported once more, then watched again.
    assert_eq!(
        as_pages(tracked.take().expect("live").ranges),
        [per_chunk..2 * per_chunk]
    );
    assert_eq!(tracked.take().expect("live").ranges, []);
    assert_eq!(tracked.unwatched_pages(), (0, 0));
    let before = faults();
    mapping.write(per_chunk, 1);
    assert_eq!(faults(), before + 1);
    let taken = tracked.take().expect("live");
    assert_eq!(taken.written_pages, 1);
    assert_eq!(as_pages(taken.ranges), [per_chunk..per_chunk + 1]);
}

#[test]
fn pages_are_watched_again_once_their_second_view_is_gone() {
    let _turn = turn();
    let mapping = Mapping::new();
    let second = Mapping::of(Arc::clone(&mapping.section), CHUNK);
    let tracked = mapping.track();
    let per_chunk = CHUNK / platform::page_size();
    assert_eq!(tracked.unwatched_pages(), (0, per_chunk));
    drop(second);
    assert_eq!(
        as_pages(tracked.take().expect("live").ranges),
        [0..per_chunk]
    );
    assert_eq!(tracked.unwatched_pages(), (0, 0));
    assert_eq!(tracked.take().expect("live").ranges, []);
}

#[test]
fn placed_buffer_stays_excluded_when_overlap_gate_is_off() {
    let _turn = turn();
    let _gate = set_watch_placed_overlap_for_test(false);
    let mapping = Mapping::new();
    let tracked = mapping.track();
    let per_chunk = CHUNK / platform::page_size();
    let hold = device_hold(mapping.base() + CHUNK, 16);
    assert!(platform::is_read_write(mapping.base() + CHUNK, CHUNK));
    hold.used_as(DeviceUse::PlacedBuffer);
    for _ in 0..2 {
        assert_eq!(
            as_pages(tracked.take().expect("live").ranges),
            [per_chunk..2 * per_chunk]
        );
    }
    assert_eq!(tracked.unwatched_pages(), (0, per_chunk));
    assert_eq!(
        tracked.cover(),
        [Cover {
            bytes: CHUNK..2 * CHUNK,
            mapped_twice: false,
            device: Some(DeviceUse::PlacedBuffer),
        }]
    );
    drop(hold);
    assert_eq!(
        as_pages(tracked.take().expect("live").ranges),
        [per_chunk..2 * per_chunk]
    );
    assert_eq!(tracked.unwatched_pages(), (0, 0));
}

#[test]
fn placed_buffer_is_writable_during_import_then_watched_when_overlap_gate_is_on() {
    let _turn = turn();
    let _gate = set_watch_placed_overlap_for_test(true);
    let mapping = Mapping::new();
    let tracked = mapping.track();
    let per_chunk = CHUNK / platform::page_size();

    let hold = device_hold(mapping.base() + CHUNK, 16);
    assert!(platform::is_read_write(mapping.base() + CHUNK, CHUNK));
    assert_eq!(
        as_pages(tracked.take().expect("live").ranges),
        [per_chunk..2 * per_chunk]
    );
    assert_eq!(tracked.unwatched_pages(), (0, per_chunk));

    hold.used_as(DeviceUse::PlacedBuffer);
    // Repeated `used_as(PlacedBuffer)` must not double-count `placed_count`.
    hold.used_as(DeviceUse::PlacedBuffer);
    // Next `take` reports the freed chunk once and re-arms page protection.
    assert_eq!(
        as_pages(tracked.take().expect("live").ranges),
        [per_chunk..2 * per_chunk]
    );
    assert_eq!(tracked.unwatched_pages(), (0, 0));
    assert!(tracked.cover().is_empty());
    assert_eq!(tracked.take().expect("live").ranges, []);

    let before = faults();
    mapping.write(per_chunk, 42);
    assert_eq!(faults(), before + 1);
    let taken = tracked.take().expect("live");
    assert_eq!(taken.written_pages, 1);
    assert_eq!(as_pages(taken.ranges), [per_chunk..per_chunk + 1]);
}

#[test]
fn unrelated_device_hold_does_not_toggle_watched_placed_buffer() {
    let _turn = turn();
    let _gate = set_watch_placed_overlap_for_test(true);
    let mapping = Mapping::new();
    let tracked = mapping.track();
    let per_chunk = CHUNK / platform::page_size();

    let placed = device_hold(mapping.base(), 16);
    placed.used_as(DeviceUse::PlacedBuffer);
    assert_eq!(
        as_pages(tracked.take().expect("live").ranges),
        [0..per_chunk]
    );
    assert_eq!(tracked.take().expect("live").ranges, []);
    assert!(!platform::is_read_write(mapping.base(), CHUNK));

    // Holding an unrelated chunk must leave the watched placed-buffer chunk armed and clean.
    let other = device_hold(mapping.base() + 2 * CHUNK, 16);
    assert!(platform::is_read_write(mapping.base() + 2 * CHUNK, CHUNK));
    assert!(!platform::is_read_write(mapping.base(), CHUNK));
    assert_eq!(
        as_pages(tracked.take().expect("live").ranges),
        [2 * per_chunk..3 * per_chunk]
    );
    assert_eq!(tracked.unwatched_pages(), (0, per_chunk));
    assert!(tracked.is_range_clean(0, 32));
    drop(other);
    assert_eq!(
        as_pages(tracked.take().expect("live").ranges),
        [2 * per_chunk..3 * per_chunk]
    );
    assert_eq!(tracked.unwatched_pages(), (0, 0));
}

#[test]
fn placed_buffer_coheld_with_non_placed_stays_excluded_until_non_placed_drops() {
    let _turn = turn();
    let _gate = set_watch_placed_overlap_for_test(true);
    let mapping = Mapping::new();
    let tracked = mapping.track();
    let per_chunk = CHUNK / platform::page_size();

    for non_placed in [
        DeviceUse::TitleOrderMirror,
        DeviceUse::ClampedSlab,
        DeviceUse::Other,
    ] {
        let non_placed_hold = device_hold(mapping.base() + CHUNK, 16);
        if non_placed != DeviceUse::Other {
            non_placed_hold.used_as(non_placed);
        }
        let placed = device_hold(mapping.base() + CHUNK, 16);
        placed.used_as(DeviceUse::PlacedBuffer);

        assert!(platform::is_read_write(mapping.base() + CHUNK, CHUNK));
        assert_eq!(
            as_pages(tracked.take().expect("live").ranges),
            [per_chunk..2 * per_chunk]
        );
        assert_eq!(tracked.unwatched_pages(), (0, per_chunk));
        if non_placed != DeviceUse::Other {
            assert_eq!(
                tracked.cover(),
                [Cover {
                    bytes: CHUNK..2 * CHUNK,
                    mapped_twice: false,
                    device: Some(non_placed),
                }]
            );
        }

        // Dropping the non-placed hold leaves only PlacedBuffer -> re-armed on next take.
        drop(non_placed_hold);
        assert_eq!(
            as_pages(tracked.take().expect("live").ranges),
            [per_chunk..2 * per_chunk]
        );
        assert_eq!(tracked.unwatched_pages(), (0, 0));
        assert!(tracked.cover().is_empty());
        assert_eq!(tracked.take().expect("live").ranges, []);

        // Transitioning a PlacedBuffer hold back to non-placed excludes immediately.
        placed.used_as(non_placed);
        assert!(platform::is_read_write(mapping.base() + CHUNK, CHUNK));
        assert_eq!(tracked.unwatched_pages(), (0, per_chunk));
        drop(placed);
        assert_eq!(
            as_pages(tracked.take().expect("live").ranges),
            [per_chunk..2 * per_chunk]
        );
        assert_eq!(tracked.unwatched_pages(), (0, 0));
    }
}

#[test]
fn dropping_placed_buffer_holds_cleans_up_counts() {
    let _turn = turn();
    let _gate = set_watch_placed_overlap_for_test(true);
    let mapping = Mapping::new();
    let tracked = mapping.track();
    let chunk_addr = mapping.base() + CHUNK;
    let backing = with_state(|state| *state.views.get(&chunk_addr).expect("section view"));

    let first = device_hold(chunk_addr, 16);
    first.used_as(DeviceUse::PlacedBuffer);
    let second = device_hold(chunk_addr, 16);
    second.used_as(DeviceUse::PlacedBuffer);
    with_state(|state| {
        let held = state.device_backing.get(&backing).expect("held");
        assert_eq!(held.count, 2);
        assert_eq!(held.placed_count, 2);
    });

    drop(first);
    with_state(|state| {
        let held = state.device_backing.get(&backing).expect("still held");
        assert_eq!(held.count, 1);
        assert_eq!(held.placed_count, 1);
    });

    drop(second);
    with_state(|state| {
        assert!(!state.device_backing.contains_key(&backing));
    });
    let per_chunk = CHUNK / platform::page_size();
    assert_eq!(
        as_pages(tracked.take().expect("live").ranges),
        [per_chunk..2 * per_chunk]
    );
    assert_eq!(tracked.unwatched_pages(), (0, 0));
    assert_eq!(tracked.take().expect("live").ranges, []);
}
