//! Views in their own tokens: the same view comes back, the table stays empty.

use std::sync::atomic::{AtomicU64, AtomicUsize};
use std::sync::{Arc, RwLock};

use gantry_host_api::descriptor::{Descriptor, DescriptorHeapDesc, DescriptorKind};
use gantry_host_api::mock::MockHost;
use gantry_host_api::resource::{BufferDesc, BufferUsage, MemoryClass};

use super::*;
use crate::heap::DescriptorRegistry;
use crate::heap::storage::{
    CpuDescriptorSlot, HeapCpuBacking, HeapEntry, OwnedHeapBacking,
    try_alloc_descriptor_heap_storage,
};
use crate::types::{
    D3D12_DESCRIPTOR_HEAP_DESC, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
};

const GUEST: u64 = 0x2_4000_0000;
const SIZE: u64 = 0x1_0000;

fn view(address: u64, size: u64, stride: u32, format: Option<Format>) -> BufferView {
    BufferView {
        address,
        size,
        stride,
        format,
    }
}

/// What view creation records for `view` of `buffer` at `offset`, at the guest address
/// `guest_va`.
fn created(
    view: BufferView,
    buffer: BufferId,
    offset: u64,
    guest_va: u64,
    is_uav: bool,
) -> BufferViewMeta {
    BufferViewMeta {
        slab_id: Some(buffer),
        slab_offset: offset,
        size: view.size,
        stride: view.stride,
        format: view.format,
        is_uav,
        is_rtas: false,
        guest_va,
        guest_host_bda: view.address,
        currently_shadow: false,
    }
}

fn mapped(host: &MockHost, addresses: &BufferAddressRegistry) -> (BufferId, u64) {
    let usage = BufferUsage {
        shader_read: true,
        unordered_access: true,
        ..BufferUsage::NONE
    };
    let buffer = host
        .create_buffer(&BufferDesc::new(SIZE, usage).in_memory(MemoryClass::Upload))
        .expect("buffer");
    addresses.insert_uma_slab(GUEST, SIZE, buffer);
    (buffer, host.buffer_address(buffer).expect("address"))
}

#[test]
fn a_view_comes_back_as_it_went_in() {
    let formats = [Format::R32Uint, Format::R32Float];
    let raw = view(0x8_0000_1000, 256, 0, None);
    let typed = view(0x8_0000_2000, 64, 4, Some(Format::R32Float));
    // The upper half of a split address space: all bits above 47 are set.
    let high = view(0xFFFF_8000_0000_1000, (1 << 40) - 1, 4095, None);
    let rtas = BufferViewMeta {
        slab_id: None,
        slab_offset: 0,
        size: 0,
        stride: 0,
        format: None,
        is_uav: false,
        is_rtas: true,
        guest_va: GUEST,
        guest_host_bda: GUEST,
        currently_shadow: false,
    };
    let unresolved = BufferViewMeta {
        slab_id: None,
        slab_offset: 0,
        ..created(raw, BufferId::new(1, 1), 0, GUEST, true)
    };
    let typed_meta = created(typed, BufferId::new(1, 1), 0, GUEST + 8, false);
    for (desc, number, meta) in [
        (raw, 0, None),
        (raw, 0, Some(unresolved)),
        (typed, 2, Some(typed_meta)),
        (high, 0, None),
        (view(GUEST, 0, 0, None), 0, Some(rtas)),
    ] {
        let words = encode(7, number, &desc, meta.as_ref()).expect("fits");
        assert!(is_token_word(words[0]) && is_view_token(words));
        let (back, meta_back) = decode(7, words, &formats).expect("decode");
        assert_eq!(back, desc);
        let without_slab = meta.map(|meta| BufferViewMeta {
            slab_id: None,
            slab_offset: 0,
            ..meta
        });
        assert_eq!(meta_back, without_slab);
    }
}

#[test]
fn a_token_that_is_not_whole_or_not_ours_is_refused() {
    let words = encode(7, 0, &view(0x1000, 64, 16, None), None).expect("fits");
    assert!(decode(8, words, &[]).is_none(), "another registry's");
    for word in 0..4 {
        let mut torn = words;
        torn[word] ^= 1;
        assert!(decode(7, torn, &[]).is_none(), "word {word} changed");
    }
    assert!(!is_token_word(0));
}

#[test]
fn a_view_the_words_cannot_hold_goes_to_the_table() {
    let fits = view(0x1000, 64, 16, None);
    assert!(encode(7, 0, &fits, None).is_some());
    for wide in [
        view(1 << 48, 64, 0, None),
        view(0x1000, 1 << 40, 0, None),
        view(0x1000, 64, 4096, None),
    ] {
        assert!(encode(7, 0, &wide, None).is_none(), "{wide:?}");
    }
    let meta = created(fits, BufferId::new(1, 1), 0, 0, false);
    assert!(
        encode(7, 0, &fits, Some(&meta)).is_none(),
        "no guest address"
    );
    let other_window = BufferViewMeta { size: 32, ..meta };
    assert!(encode(7, 0, &fits, Some(&other_window)).is_none());
}

#[test]
fn the_buffer_behind_a_view_is_the_one_creation_found_while_the_mapping_stands() {
    let host = MockHost::new();
    let addresses = BufferAddressRegistry::default();
    let (buffer, base) = mapped(&host, &addresses);
    for (offset, is_uav) in [(0, false), (0x100, true), (SIZE - 64, false)] {
        let desc = view(base + offset, 64, 16, None);
        let meta = created(desc, buffer, offset, GUEST + offset, is_uav);
        let words = encode(7, 0, &desc, Some(&meta)).expect("fits");
        let from_token = decode(7, words, &[]).expect("decode").1.expect("meta");
        assert_eq!(from_token.slab_id, None);
        let found = with_slab(from_token, &host, |meta| {
            covering_buffer(&addresses, &host, meta)
        });
        assert_eq!(found, meta, "offset {offset:#x}");
    }
}

#[test]
fn memory_unmapped_or_mapped_anew_gives_no_buffer() {
    let host = MockHost::new();
    let addresses = BufferAddressRegistry::default();
    let (buffer, base) = mapped(&host, &addresses);
    let desc = view(base + 0x100, 64, 16, None);
    let meta = created(desc, buffer, 0x100, GUEST + 0x100, true);
    let words = encode(7, 0, &desc, Some(&meta)).expect("fits");
    let from_token = decode(7, words, &[]).expect("decode").1.expect("meta");
    let look = || {
        with_slab(from_token, &host, |meta| {
            covering_buffer(&addresses, &host, meta)
        })
    };
    addresses.remove_by_id(buffer);
    assert_eq!(look().slab_id, None, "unmapped");
    let (again, new_base) = mapped(&host, &addresses);
    assert_ne!((again, new_base), (buffer, base));
    assert_eq!(look().slab_id, None, "the address holds other memory now");
}

#[test]
fn a_buffer_that_does_not_hold_the_view_is_not_taken_for_it() {
    let host = MockHost::new();
    let addresses = BufferAddressRegistry::default();
    let (first, first_base) = mapped(&host, &addresses);
    let (second, second_base) = mapped(&host, &addresses);
    for (buffer, base, other) in [(first, first_base, second), (second, second_base, first)] {
        let desc = view(base + 0x40, 64, 16, None);
        let meta = created(desc, buffer, 0x40, GUEST + 0x40, true);
        let words = encode(7, 0, &desc, Some(&meta)).expect("fits");
        let from_token = decode(7, words, &[]).expect("decode").1.expect("meta");
        assert_eq!(with_slab(from_token, &host, |_| Some(other)), from_token);
        assert_eq!(with_slab(from_token, &host, |_| Some(buffer)), meta);
    }
}

#[test]
fn a_destroyed_buffer_is_looked_up_again() {
    let host = MockHost::new();
    let addresses = BufferAddressRegistry::default();
    let (old, _) = mapped(&host, &addresses);
    addresses.remove_by_id(old);
    host.destroy_buffer(old);
    let (buffer, base) = mapped(&host, &addresses);
    let desc = view(base + 0x40, 64, 16, None);
    let meta = created(desc, buffer, 0x40, GUEST + 0x40, false);
    // What a slot keeps when a view's bytes are the same as before the buffer was replaced.
    let stale = BufferViewMeta {
        slab_id: Some(old),
        ..meta
    };
    let found = with_slab(stale, &host, |meta| {
        covering_buffer(&addresses, &host, meta)
    });
    assert_eq!(found, meta);
}

#[test]
fn ever_new_buffer_views_leave_the_table_empty() {
    let registry = DescriptorRegistry::new();
    let buffer = BufferId::new(1, 1);
    for frame in 0..1000_u64 {
        for draw in 0..20_u64 {
            let at = (frame * 20 + draw) * 256;
            let desc = view(0x8_0000_0000 + at, 256, 16, None);
            let meta = created(desc, buffer, at, GUEST + at, false);
            let words = registry
                .intern_xbox_token_with_meta(
                    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    Descriptor::Buffer(desc),
                    None,
                    Some(meta),
                )
                .expect("token");
            assert_eq!(words[0] & 0xFFFF, TAG);
        }
    }
    assert_eq!(registry.token_counts(), (0, 0, 0));
    assert_eq!(registry.token_buffer_rows(), 0);
}

#[test]
fn equal_views_have_equal_bytes_and_different_ones_differ_in_word_1() {
    let registry = DescriptorRegistry::new();
    let token = |address, size| {
        registry
            .intern_xbox_token(
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                Descriptor::Buffer(view(address, size, 16, Some(Format::R32Float))),
                None,
            )
            .expect("token")
    };
    assert_eq!(token(0x1000, 64), token(0x1000, 64));
    assert_ne!(token(0x1000, 64)[1], token(0x1000, 80)[1]);
    assert_ne!(token(0x1000, 64)[1], token(0x1040, 64)[1]);
}

#[test]
fn the_table_sync_writes_the_view_a_token_carries() {
    let mock = Arc::new(MockHost::new());
    let host: Arc<dyn HostGpu> = mock.clone();
    let addresses = BufferAddressRegistry::default();
    let (buffer, base) = mapped(&mock, &addresses);
    let registry = DescriptorRegistry::new();
    let desc = view(base + 0x200, 64, 16, None);
    let meta = created(desc, buffer, 0x200, GUEST + 0x200, true);
    let words = registry
        .intern_xbox_token_with_meta(
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            Descriptor::Buffer(desc),
            None,
            Some(meta),
        )
        .expect("token");
    let host_heap = host
        .create_descriptor_heap(&DescriptorHeapDesc {
            kind: DescriptorKind::ShaderResourceView,
            count: 4,
            shader_visible: true,
        })
        .expect("heap");
    let (storage, slots) = try_alloc_descriptor_heap_storage(4).expect("storage");
    storage[2].write_words(words);
    let entry = Arc::new(HeapEntry {
        order: crate::heap::SlotOrder::default(),
        desc: D3D12_DESCRIPTOR_HEAP_DESC {
            ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            num_descriptors: 4,
            flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            node_mask: 0,
        },
        host_heap: Some(Arc::new(
            crate::host_handle::OwnedDescriptorHeap::new_detached(Arc::clone(&host), host_heap),
        )),
        slots: RwLock::new(slots),
        texture_view_slots: Default::default(),
        buffer_bda_slots: Default::default(),
        uav_subresources: Default::default(),
        buffer_view_meta: Default::default(),
        last_reconciled_shadow_gen: AtomicU64::new(0),
        last_synced: vec![0; 4].into(),
        cpu_backing: HeapCpuBacking::Owned(OwnedHeapBacking::Heap(storage)),
        com_ptr: AtomicUsize::new(0),
        tracking: Default::default(),
    });
    registry.insert(Arc::clone(&entry)).expect("insert");
    assert!(registry.sync_heap_range(&*host, &entry, 0, 4, "test"));
    assert_eq!(
        entry.slots.read().expect("slots")[2],
        CpuDescriptorSlot::Shader(Descriptor::Buffer(desc))
    );
    let synced = entry.get_buffer_view_meta(2).expect("meta");
    let filled = with_slab(synced, &*host, |meta| {
        covering_buffer(&addresses, &*host, meta)
    });
    assert_eq!(filled, meta);
}

#[test]
fn a_newer_buffer_over_the_same_guest_range_does_not_hide_the_views_own() {
    let host = MockHost::new();
    let addresses = BufferAddressRegistry::default();
    let (buffer, base) = mapped(&host, &addresses);
    let desc = view(base + 0x100, 64, 16, None);
    let meta = created(desc, buffer, 0x100, GUEST + 0x100, false);
    // A placed buffer with memory of its own, over part of the same guest range.
    let other = host
        .create_buffer(&BufferDesc::new(SIZE, BufferUsage::CONSTANT).in_memory(MemoryClass::Upload))
        .expect("buffer");
    addresses.insert(GUEST + 0x80, SIZE, other);

    let words = encode(7, 0, &desc, Some(&meta)).expect("fits");
    let from_token = decode(7, words, &[]).expect("decode").1.expect("meta");
    let found = with_slab(from_token, &host, |meta| {
        covering_buffer(&addresses, &host, meta)
    });
    assert_eq!(found, meta);
}
