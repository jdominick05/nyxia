//! A slot whose new descriptor cannot be used must not keep the descriptor it held before.

use std::sync::atomic::{AtomicU64, AtomicUsize};
use std::sync::{Arc, RwLock};

use gantry_host_api::descriptor::{BufferView, Descriptor, DescriptorHeapDesc, DescriptorKind};
use gantry_host_api::mock::MockHost;
use gantry_host_api::resource::{BufferDesc, BufferUsage};
use gantry_host_api::{DescriptorHeapId, HostGpu, TextureViewId};

use super::commit::commit;
use super::registry::{
    ClearedTokenCandidate, DescriptorRegistry, ResolvedMirrorEntry, null_descriptor_for_heap,
};
use super::storage::{
    CpuDescriptorSlot, HeapCpuBacking, HeapEntry, OwnedHeapBacking,
    try_alloc_descriptor_heap_storage,
};
use crate::types::{
    D3D12_DESCRIPTOR_HEAP_DESC, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
};

const TY: u32 = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
/// The slot under test, with a live neighbour on each side.
const SLOT: u32 = 2;

struct Heap {
    host: Arc<MockHost>,
    host_heap: DescriptorHeapId,
    registry: DescriptorRegistry,
    entry: Arc<HeapEntry>,
    view: Descriptor,
}

impl Heap {
    /// A shader-visible heap whose slots 1 to 3 hold a buffer view the host has accepted.
    fn with_buffer_views() -> Self {
        Self::with_words(vec![0; 4])
    }

    /// [`Self::with_buffer_views`] with these `last_synced` words.
    fn with_words(words: Vec<u64>) -> Self {
        let host = Arc::new(MockHost::new());
        let shared: Arc<dyn HostGpu> = host.clone();
        let host_heap = host
            .create_descriptor_heap(&DescriptorHeapDesc {
                kind: DescriptorKind::ShaderResourceView,
                count: 4,
                shader_visible: true,
            })
            .expect("host heap");
        let buffer = host
            .create_buffer(&BufferDesc::new(512, BufferUsage::CONSTANT))
            .expect("buffer");
        let address = host.buffer_address(buffer).expect("address");
        let (storage, slots) = try_alloc_descriptor_heap_storage(4).expect("storage");
        let entry = Arc::new(HeapEntry {
            order: crate::heap::SlotOrder::default(),
            desc: D3D12_DESCRIPTOR_HEAP_DESC {
                ty: TY,
                num_descriptors: 4,
                flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                node_mask: 0,
            },
            host_heap: Some(Arc::new(
                crate::host_handle::OwnedDescriptorHeap::new_detached(shared, host_heap),
            )),
            slots: RwLock::new(slots),
            texture_view_slots: Default::default(),
            buffer_bda_slots: Default::default(),
            uav_subresources: Default::default(),
            buffer_view_meta: Default::default(),
            last_reconciled_shadow_gen: AtomicU64::new(0),
            last_synced: words.into(),
            cpu_backing: HeapCpuBacking::Owned(OwnedHeapBacking::Heap(storage)),
            com_ptr: AtomicUsize::new(0),
            tracking: Default::default(),
        });
        let registry = DescriptorRegistry::new();
        registry.insert(Arc::clone(&entry)).expect("insert");
        let heap = Self {
            host,
            host_heap,
            registry,
            entry,
            view: Descriptor::Buffer(BufferView::raw(address, 64)),
        };
        let words = heap.token(heap.view);
        for slot in 1..4 {
            heap.write(slot, words);
        }
        assert!(heap.sync());
        for slot in 1..4 {
            assert_eq!(heap.slot(slot), CpuDescriptorSlot::Shader(heap.view));
        }
        heap
    }

    fn token(&self, descriptor: Descriptor) -> [u64; 4] {
        self.registry
            .intern_xbox_token(TY, descriptor, None)
            .expect("token")
    }

    /// What the title does: write the words of a descriptor into its own table.
    fn write(&self, slot: u32, words: [u64; 4]) {
        let HeapCpuBacking::Owned(OwnedHeapBacking::Heap(storage)) = &self.entry.cpu_backing else {
            panic!("the heap owns its table");
        };
        storage[slot as usize].write_words(words);
    }

    fn sync(&self) -> bool {
        self.registry
            .sync_heap_range(&*self.host, &self.entry, 0, 4, "test")
    }

    fn slot(&self, slot: u32) -> CpuDescriptorSlot {
        self.entry.slots.read().expect("slots")[slot as usize]
    }

    fn synced(&self, slot: u32) -> u64 {
        self.entry.last_synced.get(slot as usize).unwrap()
    }

    /// Accepted writes: the host is told about each run it accepted.
    fn accepted_writes(&self) -> u32 {
        self.host.descriptor_flushes(self.host_heap).expect("heap")
    }

    fn assert_only_the_slot_is_empty(&self) {
        let null = null_descriptor_for_heap(TY).expect("null");
        assert_eq!(self.slot(SLOT), CpuDescriptorSlot::Shader(null));
        for slot in [SLOT - 1, SLOT + 1] {
            assert_eq!(self.slot(slot), CpuDescriptorSlot::Shader(self.view));
        }
    }
}

#[test]
fn an_unknown_token_empties_the_slot_once() {
    let heap = Heap::with_buffer_views();
    // Well formed, and issued by another registry: unknown to this one.
    let foreign = DescriptorRegistry::new()
        .intern_xbox_token(TY, Descriptor::Texture(TextureViewId::new(9, 1)), None)
        .expect("token");
    let before = heap.accepted_writes();
    heap.write(SLOT, foreign);
    heap.sync();
    heap.assert_only_the_slot_is_empty();
    assert_eq!(heap.synced(SLOT), foreign[1]);
    assert_eq!(heap.accepted_writes(), before + 1);
    // Judged: the same token is not written again.
    heap.sync();
    assert_eq!(heap.accepted_writes(), before + 1);
    // The slot takes the next descriptor the title writes.
    heap.write(SLOT, heap.token(heap.view));
    assert!(heap.sync());
    assert_eq!(heap.slot(SLOT), CpuDescriptorSlot::Shader(heap.view));
}

/// The token of a buffer view after the title stored a number over its first four bytes.
fn damaged(words: [u64; 4]) -> [u64; 4] {
    [
        words[0] & !0xFFFF_FFFF | 0x1234,
        words[1],
        words[2],
        words[3],
    ]
}

#[test]
fn a_damaged_buffer_view_empties_the_slot() {
    let heap = Heap::with_buffer_views();
    let words = heap.token(Descriptor::Buffer(BufferView::raw(0x5000, 32)));
    let before = heap.accepted_writes();
    heap.write(SLOT, damaged(words));
    assert!(heap.sync());
    heap.assert_only_the_slot_is_empty();
    assert_eq!(heap.synced(SLOT), 0);
    assert_eq!(heap.accepted_writes(), before + 1);
    // Written once, however often it is scanned.
    assert!(heap.sync());
    assert_eq!(heap.accepted_writes(), before + 1);
    heap.write(SLOT, heap.token(heap.view));
    assert!(heap.sync());
    assert_eq!(heap.slot(SLOT), CpuDescriptorSlot::Shader(heap.view));
}

#[test]
fn a_buffer_view_damaged_in_place_empties_the_slot() {
    let heap = Heap::with_buffer_views();
    let words = damaged(heap.token(heap.view));
    // The word the scan compares is the one it saw last.
    assert_eq!(words[1], heap.synced(SLOT));
    heap.write(SLOT, words);
    assert!(heap.sync());
    heap.assert_only_the_slot_is_empty();
    assert_eq!(heap.synced(SLOT), 0);
}

#[test]
fn a_number_that_looks_like_the_tag_does_not_make_a_token() {
    let heap = Heap::with_buffer_views();
    let mut words = damaged(heap.token(Descriptor::Buffer(BufferView::raw(0x5000, 32))));
    // The number 0x1_xxxx whose lower half is the tag.
    words[0] = words[0] & !0xFFFF_FFFF | 0x1_0000 | heap.token(heap.view)[0] & 0xFFFF;
    assert!(super::view_token::is_token_word(words[0]));
    let before = heap.accepted_writes();
    heap.write(SLOT, words);
    assert!(heap.sync());
    heap.assert_only_the_slot_is_empty();
    assert_eq!(heap.synced(SLOT), 0);
    assert!(heap.sync());
    assert_eq!(heap.accepted_writes(), before + 1);
}

#[test]
fn a_half_written_token_is_taken_once_it_is_complete() {
    let heap = Heap::with_buffer_views();
    let old = heap.token(heap.view);
    let Descriptor::Buffer(view) = heap.view else {
        panic!("a buffer view");
    };
    let next = Descriptor::Buffer(BufferView::raw(view.address, 32));
    let new = heap.token(next);
    assert_ne!(old[1], new[1]);
    heap.write(SLOT, [new[0], new[1], old[2], old[3]]);
    assert!(heap.sync());
    heap.assert_only_the_slot_is_empty();
    // Not recorded as judged: the word the scan compares stays the same when the rest arrives.
    assert_eq!(heap.synced(SLOT), 0);
    heap.write(SLOT, new);
    assert!(heap.sync());
    assert_eq!(heap.slot(SLOT), CpuDescriptorSlot::Shader(next));
}

#[test]
fn a_sync_that_crosses_a_change_does_not_bring_the_old_descriptor_back() {
    use std::sync::atomic::{AtomicBool, Ordering};
    const ROUNDS: u64 = 60_000;
    let heap = Heap::with_buffer_views();
    let buffer = heap
        .host
        .create_buffer(&BufferDesc::new(ROUNDS * 16, BufferUsage::CONSTANT))
        .expect("buffer");
    let address = heap.host.buffer_address(buffer).expect("address");
    // Another one each time: a sync cannot tell a descriptor that came back from one that stayed.
    let views: Vec<_> = (0..ROUNDS)
        .map(|round| Descriptor::Buffer(BufferView::raw(address + round * 16, 16)))
        .map(|view| (heap.token(view), CpuDescriptorSlot::Shader(view)))
        .collect();
    let done = AtomicBool::new(false);
    std::thread::scope(|scope| {
        for _ in 0..2 {
            scope.spawn(|| {
                while !done.load(Ordering::Relaxed) {
                    heap.sync();
                }
            });
        }
        for (round, (words, view)) in views.iter().enumerate() {
            heap.write(SLOT, *words);
            while !heap.sync() {}
            let held = heap.slot(SLOT);
            if held != *view {
                done.store(true, Ordering::Relaxed);
                panic!("round {round}: {held:?}");
            }
        }
        done.store(true, Ordering::Relaxed);
    });
}

#[test]
fn a_damaged_buffer_view_empties_a_heap_without_synced_words_too() {
    let heap = Heap::with_words(Vec::new());
    let words = heap.token(Descriptor::Buffer(BufferView::raw(0x5000, 32)));
    heap.write(SLOT, damaged(words));
    assert!(heap.sync());
    heap.assert_only_the_slot_is_empty();
}

#[test]
fn a_refused_descriptor_empties_the_slot_and_is_tried_again() {
    let heap = Heap::with_buffer_views();
    // The host has no such texture view.
    let refused = heap.token(Descriptor::Texture(TextureViewId::new(9, 1)));
    let before = heap.accepted_writes();
    heap.write(SLOT, refused);
    assert!(!heap.sync());
    heap.assert_only_the_slot_is_empty();
    assert_eq!(heap.accepted_writes(), before + 1);
    // Not recorded as judged, so the next sync offers it again; the slot is empty by then.
    assert_ne!(heap.synced(SLOT), refused[1]);
    assert!(!heap.sync());
    assert_eq!(heap.accepted_writes(), before + 1);
    heap.assert_only_the_slot_is_empty();
}

#[test]
fn a_slot_that_another_sync_has_done_counts_as_done() {
    let heap = Heap::with_buffer_views();
    let words = heap.token(Descriptor::Buffer(BufferView::raw(0x5000, 32)));
    let commit = |prev_w1, packed_w1| {
        let slot = ResolvedMirrorEntry {
            slot: SLOT,
            prev_w1,
            packed_w1,
            desc: heap.view,
            uav_subresource: None,
            buffer_view_meta: None,
        };
        let empty = ClearedTokenCandidate {
            slot: SLOT,
            prev_w1,
            judged_w1: packed_w1,
        };
        [(vec![slot], Vec::new()), (Vec::new(), vec![empty])].map(|(mut resolved, mut cleared)| {
            let done = commit(
                &*heap.host,
                heap.host_heap,
                &heap.entry,
                null_descriptor_for_heap(TY).expect("null"),
                true,
                &mut resolved,
                &mut cleared,
                false,
                &mut Default::default(),
            );
            (done.mirrored + done.cleared, done.undisturbed)
        })
    };
    let before = heap.accepted_writes();
    let now = heap.synced(SLOT);
    // The scan read `now` in the title's table and something older as the last sync's word.
    assert_eq!(commit(now ^ 1, now), [(0, true); 2]);
    // It read something that the other sync did not.
    assert_eq!(commit(now ^ 1, words[1]), [(0, false); 2]);
    assert_eq!(heap.accepted_writes(), before);
}

#[test]
fn the_old_descriptor_comes_back_when_the_title_writes_it_back() {
    let heap = Heap::with_buffer_views();
    let old = heap.token(heap.view);
    heap.write(
        SLOT,
        heap.token(Descriptor::Texture(TextureViewId::new(9, 1))),
    );
    assert!(!heap.sync());
    heap.assert_only_the_slot_is_empty();
    heap.write(SLOT, old);
    assert!(heap.sync());
    assert_eq!(heap.slot(SLOT), CpuDescriptorSlot::Shader(heap.view));
    assert_eq!(heap.synced(SLOT), old[1]);
}

#[test]
fn a_slot_emptied_after_a_refusal_counts_as_cleared() {
    let heap = Heap::with_buffer_views();
    let run = || {
        let mut resolved = vec![ResolvedMirrorEntry {
            slot: SLOT,
            prev_w1: heap.synced(SLOT),
            packed_w1: 1,
            desc: Descriptor::Texture(TextureViewId::new(9, 1)),
            uav_subresource: None,
            buffer_view_meta: None,
        }];
        let mut cleared = Vec::new();
        commit(
            &*heap.host,
            heap.host_heap,
            &heap.entry,
            null_descriptor_for_heap(TY).expect("null"),
            true,
            &mut resolved,
            &mut cleared,
            false,
            &mut Default::default(),
        )
    };
    let first = run();
    assert_eq!((first.mirrored, first.cleared), (0, 1));
    assert!(!first.undisturbed);
    heap.assert_only_the_slot_is_empty();
    // Empty by now: refused again, and nothing left to clear.
    let second = run();
    assert_eq!((second.mirrored, second.cleared), (0, 0));
}
