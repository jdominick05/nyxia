//! Two submissions beside each other over a heap whose guest memory has a write watch.

use std::sync::atomic::AtomicUsize;
use std::sync::mpsc::channel;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use gantry_host_api::HostGpu;
use gantry_host_api::descriptor::{BufferView, Descriptor};
use gantry_host_api::mock::MockHost;

use super::sync_bench::LargeHeapHost;
use super::*;
use crate::exports::{DirtyPagePoll, WatchedBufferMemory};
use crate::types::D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;

const SLOTS: u32 = 128;
const SLOT: u32 = 3;

/// One page of guest memory whose watch reports it dirty until a poll resets it.
#[repr(C, align(4096))]
struct Page([u8; 4096]);

struct Watched {
    page: Box<Page>,
    dirty: Mutex<bool>,
}

impl WatchedBufferMemory for Watched {
    fn base_addr(&self) -> usize {
        std::ptr::from_ref(&*self.page) as usize
    }
    fn capacity(&self) -> usize {
        4096
    }
    fn page_size(&self) -> usize {
        4096
    }
    fn poll_dirty_pages(&self, reset: bool) -> DirtyPagePoll {
        let mut dirty = self.dirty.lock().expect("dirty");
        let pages = dirty.then(|| self.base_addr()).into_iter().collect();
        *dirty &= !reset;
        DirtyPagePoll::Pages(pages)
    }
    fn reset_dirty_pages(&self) {
        *self.dirty.lock().expect("dirty") = false;
    }
}

/// A watched heap in `registry` whose guest memory holds one token in [`SLOT`], reported dirty.
fn watched_heap(registry: &DescriptorRegistry, host: &Arc<dyn HostGpu>) -> Arc<HeapEntry> {
    let token = registry
        .intern_xbox_token(
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            Descriptor::Buffer(BufferView::raw(0x1000, 64)),
            None,
        )
        .expect("token");
    // The guest's write of one token, which the watch reports.
    let mut page = Box::new(Page([0; 4096]));
    for (at, word) in token.into_iter().enumerate() {
        let from = SLOT as usize * DESCRIPTOR_HANDLE_INCREMENT + at * 8;
        page.0[from..from + 8].copy_from_slice(&word.to_ne_bytes());
    }
    let mut entry = new_test_heap_entry(host, SLOTS);
    let heap = Arc::get_mut(&mut entry).expect("not shared yet");
    heap.last_synced = vec![0u64; SLOTS as usize].into();
    heap.cpu_backing = HeapCpuBacking::Owned(OwnedHeapBacking::Watched {
        memory: Box::new(Watched {
            page,
            dirty: Mutex::new(true),
        }),
        num_descriptors: SLOTS as usize,
    });
    let _ = registry.insert(Arc::clone(&entry)).expect("insert heap");
    entry
}

fn has_descriptor(entry: &HeapEntry) -> bool {
    matches!(
        entry.slots.read().expect("slots")[SLOT as usize],
        CpuDescriptorSlot::Shader(_)
    )
}

#[test]
fn a_second_submission_waits_for_the_slots_the_first_one_polled() {
    let (begun_tx, begun_rx) = channel();
    let (go_tx, go_rx) = channel();
    let host: Arc<dyn HostGpu> = Arc::new(LargeHeapHost {
        inner: MockHost::new(),
        hold: Mutex::new(Some((begun_tx, go_rx))),
        refuse: AtomicUsize::new(0),
    });
    let registry = DescriptorRegistry::new();
    let entry = watched_heap(&registry, &host);
    let key = Arc::as_ptr(&entry) as usize;

    std::thread::scope(|scope| {
        let first = scope.spawn(|| registry.sync_all_shader_visible_heaps(&*host));
        begun_rx
            .recv_timeout(Duration::from_secs(10))
            .expect("the first is in its host write");
        let second = scope.spawn(|| registry.sync_all_shader_visible_heaps(&*host));
        std::thread::sleep(Duration::from_millis(300));
        assert!(
            !second.is_finished(),
            "the second counted the heap as covered before the host had the slot"
        );
        go_tx.send(()).expect("let go");
        assert!(first.join().expect("first").contains(&key));
        assert!(second.join().expect("second").contains(&key));
    });
    assert!(has_descriptor(&entry));
}

#[test]
fn a_slot_the_host_refused_is_written_by_the_next_submission() {
    let host: Arc<dyn HostGpu> = Arc::new(LargeHeapHost {
        inner: MockHost::new(),
        hold: Mutex::default(),
        // Refuse the single-slot write on the first submission.
        refuse: AtomicUsize::new(1),
    });
    let registry = DescriptorRegistry::new();
    let entry = watched_heap(&registry, &host);
    let key = Arc::as_ptr(&entry) as usize;

    let first = registry.sync_all_shader_visible_heaps(&*host);
    assert!(!first.contains(&key), "the host does not have the slot");
    assert!(!has_descriptor(&entry));
    // The watch reports nothing any more.
    let second = registry.sync_all_shader_visible_heaps(&*host);
    assert!(second.contains(&key));
    assert!(has_descriptor(&entry));
}
