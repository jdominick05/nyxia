//! The written-page sync against a tracker that reports what a test tells it to, over a placed
//! sampler heap.

use std::ops::Range;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use gantry_host_api::HostGpu;
use gantry_host_api::descriptor::{Descriptor, DescriptorHeapDesc, DescriptorKind, SamplerDesc};
use gantry_host_api::mock::MockHost;
use nyxia_os::write_track::{Taken, TrackedWrites, WriteTracker};

use super::*;
use crate::exports::{GuestMemoryPin, GuestMemoryPinner};
use crate::heap::{CpuDescriptorSlot, CpuDescriptorSlotStorage, try_alloc_descriptor_heap_storage};
use crate::host_handle::OwnedDescriptorHeap;
use crate::placement::PlacementBacking;
use crate::types::{
    D3D12_DESCRIPTOR_HEAP_DESC, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
    D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
};

const SLOTS: u32 = 64;

/// The byte ranges the next `take` reports, whether tracking is lost, and the pages each take
/// says were written.
#[derive(Clone, Default)]
struct Told(Arc<Mutex<(Vec<Range<usize>>, bool, usize)>>);

impl Told {
    fn written(&self, slot: u32) {
        let at = slot as usize * DESCRIPTOR_HANDLE_INCREMENT;
        self.0
            .lock()
            .unwrap()
            .0
            .push(at..at + DESCRIPTOR_HANDLE_INCREMENT);
    }
}

impl WriteTracker for Told {
    fn track(&self, _addr: usize, _len: usize) -> Option<Box<dyn TrackedWrites>> {
        Some(Box::new(self.clone()))
    }
}

impl TrackedWrites for Told {
    fn take(&self) -> Option<Taken> {
        let mut told = self.0.lock().unwrap();
        let written_pages = told.2;
        (!told.1).then(|| Taken {
            ranges: std::mem::take(&mut told.0),
            written_pages,
        })
    }

    fn peek(&self) -> Option<Vec<Range<usize>>> {
        let told = self.0.lock().unwrap();
        (!told.1).then(|| told.0.clone())
    }

    fn unwatched_pages(&self) -> (usize, usize) {
        (0, 0)
    }
}

struct Heap {
    memory: Box<[CpuDescriptorSlotStorage]>,
    registry: DescriptorRegistry,
    host: Arc<dyn HostGpu>,
    entry: Arc<HeapEntry>,
    told: Told,
}

impl Heap {
    fn new(mode: WriteTrackingMode) -> Self {
        Self::with(Some(mode))
    }

    /// A placed heap, with write tracking only where `mode` names one.
    fn with(mode: Option<WriteTrackingMode>) -> Self {
        let (memory, slots) = try_alloc_descriptor_heap_storage(SLOTS).expect("storage");
        let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
        let host_heap = host
            .create_descriptor_heap(&DescriptorHeapDesc {
                kind: DescriptorKind::Sampler,
                count: SLOTS,
                shader_visible: true,
            })
            .expect("host heap");
        let address = memory.as_ptr() as usize;
        let byte_len = SLOTS as usize * DESCRIPTOR_HANDLE_INCREMENT;
        let entry = Arc::new(HeapEntry {
            order: crate::heap::SlotOrder::default(),
            desc: D3D12_DESCRIPTOR_HEAP_DESC {
                ty: D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
                num_descriptors: SLOTS,
                flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                node_mask: 0,
            },
            host_heap: Some(Arc::new(OwnedDescriptorHeap::new_detached(
                Arc::clone(&host),
                host_heap,
            ))),
            slots: RwLock::new(slots),
            texture_view_slots: Default::default(),
            buffer_bda_slots: Default::default(),
            uav_subresources: Default::default(),
            buffer_view_meta: Default::default(),
            last_reconciled_shadow_gen: AtomicU64::new(0),
            last_synced: vec![0; SLOTS as usize].into(),
            cpu_backing: HeapCpuBacking::Placed(PlacementBacking { address, byte_len }),
            com_ptr: AtomicUsize::new(0),
            tracking: Default::default(),
        });
        let registry = DescriptorRegistry::new();
        registry.set_memory_hooks(
            Some(Arc::new(move |_| {
                Some(crate::exports::GuestVirtualAllocation {
                    allocation_base: address,
                    allocation_size: byte_len,
                    region_base: address,
                    region_size: byte_len,
                    committed: true,
                    protection: 0x04,
                    is_physical: false,
                })
            })),
            None,
        );
        registry.try_insert(Arc::clone(&entry)).expect("insert");
        let told = Told::default();
        if let Some(mode) = mode {
            registry.set_write_tracking(Arc::new(told.clone()), mode);
            registry.set_write_tracking_warmup(0);
        }
        Self {
            memory,
            registry,
            host,
            entry,
            told,
        }
    }

    /// Store a sampler token into `slot`, telling no one.
    fn store(&self, slot: u32) {
        let words = self
            .registry
            .intern_xbox_token(
                D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
                Descriptor::Sampler(SamplerDesc::default()),
                None,
            )
            .expect("token");
        self.memory[slot as usize].write_words(words);
    }

    fn sync(&self) {
        let covered = self.registry.sync_all_shader_visible_heaps(&*self.host);
        assert!(covered.contains(&(Arc::as_ptr(&self.entry) as usize)));
    }

    fn mirrored(&self, slot: u32) -> bool {
        matches!(
            self.entry.slots.read().unwrap()[slot as usize],
            CpuDescriptorSlot::Shader(Descriptor::Sampler(_))
        )
    }
}

#[test]
fn check_mode_reads_everything_and_counts_what_the_written_pages_missed() {
    let heap = Heap::new(WriteTrackingMode::Check);
    heap.sync();

    heap.store(3);
    heap.told.written(3);
    heap.sync();
    assert!(heap.mirrored(3));
    assert_eq!(heap.registry.write_tracking_misses(), 0);

    // A store that no written page holds is mirrored all the same, and counted.
    heap.store(40);
    heap.sync();
    assert!(heap.mirrored(40));
    assert_eq!(heap.registry.write_tracking_misses(), 1);
}

#[test]
fn on_mode_reads_only_what_was_written() {
    let heap = Heap::new(WriteTrackingMode::On);
    heap.store(1);
    // The first sync reads the whole heap.
    heap.sync();
    assert!(heap.mirrored(1));

    heap.store(3);
    heap.store(40);
    heap.told.written(40);
    heap.sync();
    assert!(heap.mirrored(40));
    assert!(!heap.mirrored(3));
}

#[test]
fn a_slot_marked_stale_is_judged_again_without_a_write() {
    let heap = Heap::new(WriteTrackingMode::On);
    heap.store(7);
    heap.sync();
    heap.entry.set_last_synced_word(7, 0);
    heap.entry.slots.write().unwrap()[7] = CpuDescriptorSlot::Empty;

    heap.sync();
    assert!(!heap.mirrored(7));
    heap.entry.tracking.note_stale(7..8);
    heap.sync();
    assert!(heap.mirrored(7));
}

#[test]
fn a_heap_that_loses_tracking_is_read_in_full_again() {
    let heap = Heap::new(WriteTrackingMode::On);
    heap.sync();
    heap.told.0.lock().unwrap().1 = true;
    heap.store(9);
    heap.sync();
    assert!(heap.mirrored(9));
    heap.store(10);
    heap.sync();
    assert!(heap.mirrored(10));
}

#[test]
fn runs_merge_and_cover() {
    let runs = merged(vec![8..9, 1..3, 2..5, 9..12, 30..40], 32);
    assert_eq!(runs, [1..5, 8..12, 30..32]);
    for (slot, covered) in [
        (0, false),
        (1, true),
        (4, true),
        (5, false),
        (11, true),
        (31, true),
    ] {
        assert_eq!(covers(&runs, slot), covered, "slot {slot}");
    }
}

#[test]
fn without_tracking_a_sync_takes_no_tracking_lock() {
    let heap = Heap::with(None);
    heap.store(3);
    let held = heap.entry.tracking.state.lock().unwrap();
    let (done, synced) = std::sync::mpsc::channel();
    std::thread::scope(|scope| {
        scope.spawn(|| {
            heap.sync();
            done.send(()).unwrap();
        });
        let waited = synced.recv_timeout(std::time::Duration::from_secs(20));
        drop(held);
        assert!(waited.is_ok(), "the sync waited for the tracking lock");
    });
    assert!(heap.mirrored(3));
}

#[test]
fn the_cover_line_names_each_run_and_counts_what_it_leaves_out() {
    let run = |at: usize| Cover {
        bytes: at * 4096..(at + 1) * 4096,
        mapped_twice: true,
        device: None,
    };
    assert_eq!(
        cover_line(64, 1, 0, &[]),
        "[nyxia-d3d12] descriptor write tracking heap_slots=64 watched_pages=1 unwatched_pages=0"
    );
    let runs: Vec<Cover> = (0..MAX_COVER_RUNS + 2).map(|n| run(2 * n)).collect();
    let line = cover_line(64, 0, 18, &runs);
    assert!(line.contains(": second mapping 4 KiB at +0 KiB, second mapping 4 KiB at +8 KiB"));
    assert!(line.ends_with(", 2 more runs"));
}

#[test]
fn a_heap_is_read_whole_before_it_is_first_tracked() {
    let heap = Heap::new(WriteTrackingMode::On);
    heap.registry.set_write_tracking_warmup(2);
    for slot in [1, 2] {
        heap.store(slot);
        heap.sync();
        assert!(heap.mirrored(slot));
    }
    assert_eq!(heap.registry.write_tracking_totals().0, 0);
    heap.sync();
    assert_eq!(heap.registry.write_tracking_totals().0, 1);
}

#[test]
fn takes_that_cost_more_than_reading_all_are_given_up_for_a_while() {
    let heap = Heap::new(WriteTrackingMode::On);
    heap.registry.set_write_tracking_warmup(1);
    heap.sync();
    heap.sync();
    assert_eq!(heap.registry.write_tracking_totals(), (1, 0, 0));
    // As many faults as make three seconds.
    heap.told.0.lock().unwrap().2 = 1_000_000;
    heap.sync();
    assert_eq!(heap.registry.write_tracking_totals(), (1, 1, 1_000_000));
    heap.told.0.lock().unwrap().2 = 0;
    // Read whole: a store nobody noted is mirrored.
    heap.store(5);
    for _ in 0..64 {
        heap.sync();
    }
    assert!(heap.mirrored(5));
    assert_eq!(heap.registry.write_tracking_totals().0, 1);
    heap.sync();
    assert_eq!(heap.registry.write_tracking_totals().0, 2);
}

#[test]
fn written_runs_are_read_under_one_pin() {
    struct Pin;
    impl GuestMemoryPin for Pin {}
    struct Pinner(Arc<AtomicUsize>);
    impl GuestMemoryPinner for Pinner {
        fn pin_readable(&self, _addr: usize, _size: usize) -> Option<Box<dyn GuestMemoryPin>> {
            self.0.fetch_add(1, Ordering::SeqCst);
            Some(Box::new(Pin))
        }
    }
    let heap = Heap::new(WriteTrackingMode::On);
    heap.sync();
    let pins = Arc::new(AtomicUsize::new(0));
    heap.registry
        .set_memory_hooks(None, Some(Arc::new(Pinner(Arc::clone(&pins)))));
    let slots = [1, 20, 21, 40, 63];
    for slot in slots {
        heap.store(slot);
        heap.told.written(slot);
    }
    heap.store(30);
    heap.sync();
    assert_eq!(pins.load(Ordering::SeqCst), 1);
    for slot in slots {
        assert!(heap.mirrored(slot), "slot {slot}");
    }
    assert!(!heap.mirrored(30), "between two written runs");
}

#[test]
fn changed_pages_are_counted_from_the_heaps_first_page_and_once_a_frame() {
    let heap = Heap::new(WriteTrackingMode::On);
    let entry = &heap.entry;
    // Half way into a page: slot 64 lies in the second one.
    let address = 4096 * 7 + 2048;
    let pages = |slots: &[u32], frame| changed_pages(entry, address, slots.iter().copied(), frame);
    assert_eq!(pages(&[0, 1, 63], 1), (1, 1));
    assert_eq!(pages(&[64, 2], 1), (2, 1));
    assert_eq!(pages(&[64], 1), (1, 0));
    assert_eq!(pages(&[64], 2), (1, 1));
    assert_eq!(pages(&[], 2), (0, 0));
}

/// Every import of guest memory has an [`crate::resource::ActiveHostImportRegistry`] guard.
#[cfg(windows)]
#[test]
fn an_import_guard_keeps_its_pages_unwatched_while_it_lives() {
    use crate::resource::ActiveHostImportRegistry;
    const VIEW: usize = 64 * 1024;
    const SIZE: usize = 8 * VIEW;
    nyxia_os::write_track::enable();
    let memory = nyxia_os::default_memory();
    let section = Arc::new(nyxia_os::PhysicalSection::allocate(SIZE).expect("section"));
    let region = memory
        .reserve_physical_at(None, SIZE, VIEW)
        .expect("reserve");
    memory
        .map_physical_runs(
            &region,
            0,
            SIZE,
            &[nyxia_os::PhysicalMapping {
                va_offset: 0,
                len: SIZE,
                section,
                section_offset: 0,
            }],
        )
        .expect("map");
    let tracked = nyxia_os::write_track::default_write_tracker()
        .track(region.base(), SIZE)
        .expect("tracked");
    let imports = ActiveHostImportRegistry::default();
    let per_view = VIEW / 4096;
    let reserved = imports.try_reserve(region.base() + VIEW, 16).expect("free");
    let (_, _, clamped) = imports
        .try_reserve_clamped(
            region.base() + 3 * VIEW,
            16,
            region.base() + 3 * VIEW,
            region.base() + 4 * VIEW,
            VIEW,
        )
        .expect("free");
    tracked.take().expect("live");
    assert_eq!(tracked.unwatched_pages(), (0, 2 * per_view));
    drop((reserved, clamped));
    // Reported once more, and watched again.
    assert_eq!(
        tracked.take().expect("live").ranges,
        [VIEW..2 * VIEW, 3 * VIEW..4 * VIEW]
    );
    assert_eq!(tracked.unwatched_pages(), (0, 0));
    assert_eq!(tracked.take().expect("live").ranges, []);
    drop(tracked);
    memory.free(region).expect("free");
}
