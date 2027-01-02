use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::mem::size_of;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use gantry_host_api::descriptor::{BufferView, Descriptor, DescriptorRange};
use gantry_host_api::resource::Format;
use gantry_host_api::{DescriptorHeapId, HostGpu, TextureId, TextureViewId};

use crate::com::{E_INVALIDARG, E_OUTOFMEMORY, HRESULT};
use crate::placement::PlacementBacking;
use crate::types::{
    D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_DESCRIPTOR_HEAP_DESC,
    D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
};

use super::descriptor_heap::{
    is_live_heap, live_heap_objects, lookup_live_heap, register_live_heap, unregister_live_heap,
};
use super::*;

fn test_entry(count: u32) -> Arc<HeapEntry> {
    let (storage, slots) = try_alloc_descriptor_heap_storage(count).expect("storage");
    Arc::new(HeapEntry {
        order: crate::heap::SlotOrder::default(),
        desc: D3D12_DESCRIPTOR_HEAP_DESC {
            ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            num_descriptors: count,
            flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            node_mask: 0,
        },
        host_heap: None,
        slots: RwLock::new(slots),
        texture_view_slots: Default::default(),
        buffer_bda_slots: Default::default(),
        uav_subresources: Default::default(),
        buffer_view_meta: Default::default(),
        last_reconciled_shadow_gen: AtomicU64::new(0),
        last_synced: Default::default(),
        cpu_backing: HeapCpuBacking::Owned(OwnedHeapBacking::Heap(storage)),
        com_ptr: AtomicUsize::new(0),
        tracking: Default::default(),
    })
}

fn placed_entry(count: u32, address: usize) -> Arc<HeapEntry> {
    let slots = try_alloc_descriptor_heap_mirror(count).expect("mirror");
    Arc::new(HeapEntry {
        order: crate::heap::SlotOrder::default(),
        desc: D3D12_DESCRIPTOR_HEAP_DESC {
            ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            num_descriptors: count,
            flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            node_mask: 0,
        },
        host_heap: None,
        slots: RwLock::new(slots),
        texture_view_slots: Default::default(),
        buffer_bda_slots: Default::default(),
        uav_subresources: Default::default(),
        buffer_view_meta: Default::default(),
        last_reconciled_shadow_gen: AtomicU64::new(0),
        last_synced: Default::default(),
        cpu_backing: HeapCpuBacking::Placed(PlacementBacking {
            address,
            byte_len: count as usize * DESCRIPTOR_HANDLE_INCREMENT,
        }),
        com_ptr: AtomicUsize::new(0),
        tracking: Default::default(),
    })
}

#[test]
fn registry_insert_rejects_zero_and_exhaustion_and_resolves_pointer_values() {
    let registry = DescriptorRegistry::new();
    let entry = test_entry(2);
    let id = registry.insert(Arc::clone(&entry)).expect("fresh id");
    assert_eq!(id, 1);
    let base = entry.cpu_base();
    assert_eq!(base % DESCRIPTOR_HANDLE_INCREMENT, 0);
    let resolved = registry
        .resolve_cpu_handle(D3D12_CPU_DESCRIPTOR_HANDLE { ptr: base })
        .expect("base resolves");
    assert_eq!(resolved.heap_id, id);
    assert_eq!(resolved.slot, 0);
    let last = registry
        .resolve_cpu_handle(D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: base + DESCRIPTOR_HANDLE_INCREMENT,
        })
        .expect("last slot resolves");
    assert_eq!(last.slot, 1);
    assert!(
        registry
            .resolve_cpu_handle(D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: base + 2 * DESCRIPTOR_HANDLE_INCREMENT,
            })
            .is_none()
    );
    assert!(
        registry
            .resolve_cpu_handle(D3D12_CPU_DESCRIPTOR_HANDLE { ptr: base + 1 })
            .is_none()
    );

    let exhausted = DescriptorRegistry::new();
    exhausted.next_id.store(u32::MAX, Ordering::Relaxed);
    assert!(exhausted.insert(Arc::clone(&entry)).is_none());
    exhausted.next_id.store(0, Ordering::Relaxed);
    assert!(exhausted.insert(Arc::clone(&entry)).is_none());

    registry.remove(id);
    assert!(
        registry
            .resolve_cpu_handle(D3D12_CPU_DESCRIPTOR_HANDLE { ptr: base })
            .is_none()
    );
}

#[test]
fn storage_allocation_rejects_over_cap_counts_before_allocating() {
    for count in [MAX_DESCRIPTOR_HEAP_DESCRIPTORS + 1, u32::MAX] {
        assert!(matches!(
            try_alloc_descriptor_heap_storage(count),
            Err(hr) if hr == E_OUTOFMEMORY
        ));
    }
}

#[test]
fn storage_cleanup_helper_releases_host_heap_only_on_failure() {
    let host_id = DescriptorHeapId::new(7, 1);
    let mut released = Vec::new();
    let result = try_alloc_descriptor_heap_storage_or_release(
        4,
        Some(host_id),
        |_| Err(E_OUTOFMEMORY),
        |id| released.push(id),
    );
    assert!(matches!(result, Err(hr) if hr == E_OUTOFMEMORY));
    assert_eq!(released, vec![host_id]);

    let mut released = 0usize;
    let result = try_alloc_descriptor_heap_storage_or_release(
        4,
        None,
        |_| Err(E_INVALIDARG),
        |_| released += 1,
    );
    assert!(matches!(result, Err(hr) if hr == E_INVALIDARG));
    assert_eq!(released, 0);

    let mut released = 0usize;
    let (storage, slots) = try_alloc_descriptor_heap_storage_or_release(
        3,
        Some(host_id),
        try_alloc_descriptor_heap_storage,
        |_| released += 1,
    )
    .expect("small allocation succeeds");
    assert_eq!(storage.len(), 3);
    assert_eq!(slots.len(), 3);
    assert_eq!(released, 0);
}

#[test]
fn cap_storage_and_mirror_arithmetic_matches_documentation() {
    let cap = MAX_DESCRIPTOR_HEAP_DESCRIPTORS as usize;
    assert_eq!(
        size_of::<CpuDescriptorSlotStorage>(),
        DESCRIPTOR_HANDLE_INCREMENT
    );
    assert_eq!(
        cap * size_of::<CpuDescriptorSlotStorage>(),
        64 * 1024 * 1024
    );
    let mirror_bytes = cap * size_of::<CpuDescriptorSlot>();
    let combined = cap * (DESCRIPTOR_HANDLE_INCREMENT + size_of::<CpuDescriptorSlot>());
    assert_eq!(combined, 64 * 1024 * 1024 + mirror_bytes);
    assert!(combined > 64 * 1024 * 1024);
    assert!(combined < 1024 * 1024 * 1024);
    // Placed backing allocates only the mirror locally.
    assert_eq!(
        try_alloc_descriptor_heap_mirror(8).expect("mirror").len() * size_of::<CpuDescriptorSlot>(),
        8 * size_of::<CpuDescriptorSlot>()
    );
}

#[test]
fn registry_pointer_value_alias_on_reused_address_is_deterministic() {
    let registry = DescriptorRegistry::new();
    let entry = test_entry(2);
    let first_id = registry.insert(Arc::clone(&entry)).expect("first heap id");
    let base = entry.cpu_base();
    let handle = D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: base + DESCRIPTOR_HANDLE_INCREMENT,
    };
    let resolved = registry
        .resolve_cpu_handle(handle)
        .expect("live handle resolves");
    assert_eq!((resolved.heap_id, resolved.slot), (first_id, 1));
    registry.remove(first_id);
    assert!(registry.resolve_cpu_handle(handle).is_none());
    let second_id = registry.insert(Arc::clone(&entry)).expect("second heap id");
    assert_ne!(first_id, second_id);
    let aliased = registry
        .resolve_cpu_handle(handle)
        .expect("reused backing address aliases the new live heap");
    assert_eq!(aliased.heap_id, second_id);
    assert_eq!(aliased.slot, 1);
    assert!(Arc::ptr_eq(&aliased.entry, &entry));
    registry.remove(second_id);
    assert!(registry.resolve_cpu_handle(handle).is_none());
}

#[test]
fn registry_recovers_from_poisoned_lock() {
    let registry = DescriptorRegistry::new();
    let entry = test_entry(1);
    let result = std::thread::scope(|scope| {
        scope
            .spawn(|| {
                let _guard = registry.heaps.write().unwrap();
                panic!("poison registry lock intentionally");
            })
            .join()
    });
    assert!(result.is_err());
    assert!(registry.heaps.is_poisoned());
    let id = registry
        .insert(Arc::clone(&entry))
        .expect("insert recovers");
    assert_eq!(id, 1);
    let base = entry.cpu_base();
    assert!(
        registry
            .resolve_cpu_handle(D3D12_CPU_DESCRIPTOR_HANDLE { ptr: base })
            .is_some()
    );
    registry.remove(id);
    assert!(
        registry
            .resolve_cpu_handle(D3D12_CPU_DESCRIPTOR_HANDLE { ptr: base })
            .is_none()
    );
}

#[test]
fn live_heap_registry_recovers_from_poisoned_lock() {
    let entry = test_entry(1);
    register_live_heap(0x2000, 1, Arc::clone(&entry));
    let result = std::thread::scope(|scope| {
        scope
            .spawn(|| {
                let _guard = live_heap_objects().write().unwrap();
                panic!("poison live heap registry lock intentionally");
            })
            .join()
    });
    assert!(result.is_err());
    assert!(live_heap_objects().is_poisoned());
    let (heap_id, got) = lookup_live_heap(0x2000usize as *const c_void).expect("lookup recovers");
    assert_eq!(heap_id, 1);
    assert_eq!(got.cpu_base(), entry.cpu_base());
    assert!(is_live_heap(0x2000usize as *const c_void));
    unregister_live_heap(0x2000);
    assert!(!is_live_heap(0x2000usize as *const c_void));
}

#[test]
fn placed_backing_uses_guest_address_and_only_a_local_mirror() {
    let registry = DescriptorRegistry::new();
    let address = 0x2000_0400usize;
    let entry = placed_entry(4, address);
    assert!(entry.is_placed());
    assert_eq!(entry.cpu_base(), address);
    assert_eq!(
        entry.cpu_range(),
        Some((address, 4 * DESCRIPTOR_HANDLE_INCREMENT))
    );
    {
        let slots = entry.slots.read().unwrap();
        assert_eq!(slots.len(), 4);
        assert!(
            slots
                .iter()
                .all(|slot| matches!(slot, CpuDescriptorSlot::Empty))
        );
    }
    let id = registry.try_insert(Arc::clone(&entry)).expect("placed id");
    let base = registry
        .resolve_cpu_handle(D3D12_CPU_DESCRIPTOR_HANDLE { ptr: address })
        .expect("placed base resolves");
    assert_eq!((base.heap_id, base.slot), (id, 0));
    assert!(Arc::ptr_eq(&base.entry, &entry));
    let last = registry
        .resolve_cpu_handle(D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: address + 3 * DESCRIPTOR_HANDLE_INCREMENT,
        })
        .expect("placed last resolves");
    assert_eq!((last.heap_id, last.slot), (id, 3));
    for ptr in [
        0,
        address + 1,
        address + 4 * DESCRIPTOR_HANDLE_INCREMENT,
        address + 4 * DESCRIPTOR_HANDLE_INCREMENT + 32,
        address - DESCRIPTOR_HANDLE_INCREMENT,
        0x9999_0000,
    ] {
        assert!(
            registry
                .resolve_cpu_handle(D3D12_CPU_DESCRIPTOR_HANDLE { ptr })
                .is_none(),
            "ptr={ptr:#x} must not resolve"
        );
    }
    registry.remove(id);
    assert!(
        registry
            .resolve_cpu_handle(D3D12_CPU_DESCRIPTOR_HANDLE { ptr: address })
            .is_none()
    );

    let owned = test_entry(4);
    assert!(!owned.is_placed());
    assert_eq!(owned.cpu_base() % DESCRIPTOR_HANDLE_INCREMENT, 0);
    assert_eq!(
        owned.cpu_range(),
        Some((owned.cpu_base(), 4 * DESCRIPTOR_HANDLE_INCREMENT))
    );
}

#[test]
fn mirror_allocation_rejects_over_cap_counts_before_allocating() {
    for count in [MAX_DESCRIPTOR_HEAP_DESCRIPTORS + 1, u32::MAX] {
        assert!(matches!(
            try_alloc_descriptor_heap_mirror(count),
            Err(hr) if hr == E_OUTOFMEMORY
        ));
    }
    assert_eq!(
        try_alloc_descriptor_heap_mirror(2)
            .expect("small mirror")
            .len(),
        2
    );
}

#[test]
fn generic_backing_cleanup_helper_releases_host_heap_only_on_failure() {
    let host_id = DescriptorHeapId::new(9, 1);
    let mut released = Vec::new();
    let result: Result<(HeapCpuBacking, Vec<CpuDescriptorSlot>), HRESULT> =
        try_alloc_descriptor_heap_backing_or_release(
            Some(host_id),
            || {
                let mirror = try_alloc_descriptor_heap_mirror(3)?;
                Ok((
                    HeapCpuBacking::Placed(PlacementBacking {
                        address: 0x4000_0000,
                        byte_len: 3 * DESCRIPTOR_HANDLE_INCREMENT,
                    }),
                    mirror,
                ))
            },
            |id| released.push(id),
        );
    let (backing, mirror) = result.expect("placed allocation succeeds");
    assert!(matches!(backing, HeapCpuBacking::Placed(_)));
    assert_eq!(mirror.len(), 3);
    assert!(released.is_empty());

    let mut released = Vec::new();
    let result: Result<Vec<CpuDescriptorSlot>, HRESULT> =
        try_alloc_descriptor_heap_backing_or_release(
            Some(host_id),
            || Err(E_OUTOFMEMORY),
            |id| released.push(id),
        );
    assert!(matches!(result, Err(hr) if hr == E_OUTOFMEMORY));
    assert_eq!(released, vec![host_id]);

    let mut released = 0usize;
    let result: Result<Vec<CpuDescriptorSlot>, HRESULT> =
        try_alloc_descriptor_heap_backing_or_release(None, || Err(E_INVALIDARG), |_| released += 1);
    assert!(matches!(result, Err(hr) if hr == E_INVALIDARG));
    assert_eq!(released, 0);

    // A real placed mirror cap rejection flows through the same single host-heap cleanup.
    let mut released = Vec::new();
    let result: Result<(HeapCpuBacking, Vec<CpuDescriptorSlot>), HRESULT> =
        try_alloc_descriptor_heap_backing_or_release(
            Some(host_id),
            || {
                let mirror = try_alloc_descriptor_heap_mirror(MAX_DESCRIPTOR_HEAP_DESCRIPTORS + 1)?;
                Ok((
                    HeapCpuBacking::Placed(PlacementBacking {
                        address: 0x4000_0000,
                        byte_len: 32,
                    }),
                    mirror,
                ))
            },
            |id| released.push(id),
        );
    assert!(matches!(result, Err(hr) if hr == E_OUTOFMEMORY));
    assert_eq!(released, vec![host_id]);
}

#[test]
fn registry_rejects_duplicate_partial_and_owned_overlaps_and_allows_adjacent() {
    let registry = DescriptorRegistry::new();
    let base = 0x2000_0400usize;
    let first = placed_entry(4, base); // [base, base + 128)
    let first_id = registry.try_insert(Arc::clone(&first)).expect("first");
    assert_eq!(first_id, 1);
    assert!(!registry.cpu_range_available(base, 4 * DESCRIPTOR_HANDLE_INCREMENT));
    assert!(!registry.cpu_range_available(base + 32, 4 * DESCRIPTOR_HANDLE_INCREMENT));
    assert!(!registry.cpu_range_available(base - 32, 4 * DESCRIPTOR_HANDLE_INCREMENT));
    assert!(!registry.cpu_range_available(0, 32));
    assert!(!registry.cpu_range_available(base, 0));
    assert!(!registry.cpu_range_available(usize::MAX, 2));

    for overlapping in [
        placed_entry(4, base),
        placed_entry(4, base + 32),
        placed_entry(4, base - 32),
        placed_entry(2, base + 64),
        placed_entry(1, base),
        placed_entry(8, base - 64),
    ] {
        assert_eq!(
            registry.try_insert(overlapping).err(),
            Some(RegistryInsertError::RangeConflict)
        );
    }
    // Conflict rejections did not consume IDs.
    assert!(registry.cpu_range_available(base - 64, 64));
    assert!(registry.cpu_range_available(base + 128, 64));
    let lower = placed_entry(2, base - 64); // adjacent below
    let upper = placed_entry(2, base + 128); // adjacent above
    assert_eq!(registry.try_insert(lower).expect("lower adjacent"), 2);
    assert_eq!(registry.try_insert(upper).expect("upper adjacent"), 3);

    // Overlap with a live host-owned heap's boxed storage is rejected too.
    let owned_registry = DescriptorRegistry::new();
    let owned = test_entry(4);
    let owned_base = owned.cpu_base();
    let owned_id = owned_registry
        .try_insert(Arc::clone(&owned))
        .expect("owned");
    assert!(!owned_registry.cpu_range_available(owned_base, 4 * DESCRIPTOR_HANDLE_INCREMENT));
    assert_eq!(
        owned_registry.try_insert(placed_entry(4, owned_base)).err(),
        Some(RegistryInsertError::RangeConflict)
    );
    assert_eq!(
        owned_registry
            .try_insert(placed_entry(2, owned_base + 32))
            .err(),
        Some(RegistryInsertError::RangeConflict)
    );
    owned_registry.remove(owned_id);

    // Removal unregisters the range; reusing it succeeds with a new ID.
    registry.remove(first_id);
    assert!(registry.cpu_range_available(base, 4 * DESCRIPTOR_HANDLE_INCREMENT));
    let reused_id = registry
        .try_insert(placed_entry(4, base))
        .expect("reused range");
    assert_ne!(reused_id, first_id);
    assert_eq!(registry.get(reused_id).unwrap().cpu_base(), base);
}

#[test]
fn malformed_backing_ranges_fail_closed() {
    let make = |address: usize, byte_len: usize| {
        Arc::new(HeapEntry {
            order: crate::heap::SlotOrder::default(),
            desc: D3D12_DESCRIPTOR_HEAP_DESC {
                ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                num_descriptors: 4,
                flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                node_mask: 0,
            },
            host_heap: None,
            slots: RwLock::new(vec![CpuDescriptorSlot::Empty; 4]),
            texture_view_slots: Default::default(),
            buffer_bda_slots: Default::default(),
            uav_subresources: Default::default(),
            buffer_view_meta: Default::default(),
            last_reconciled_shadow_gen: AtomicU64::new(0),
            last_synced: Default::default(),
            cpu_backing: HeapCpuBacking::Placed(PlacementBacking { address, byte_len }),
            com_ptr: AtomicUsize::new(0),
            tracking: Default::default(),
        })
    };
    let registry = DescriptorRegistry::new();
    for (address, byte_len) in [
        (0usize, 4 * DESCRIPTOR_HANDLE_INCREMENT),
        (0x2000_0000 + 16, 4 * DESCRIPTOR_HANDLE_INCREMENT),
        (0x2000_0000, 0),
        (0x2000_0000, 3 * DESCRIPTOR_HANDLE_INCREMENT),
        (0x2000_0000, 5 * DESCRIPTOR_HANDLE_INCREMENT),
        (usize::MAX - 31, 4 * DESCRIPTOR_HANDLE_INCREMENT),
    ] {
        let entry = make(address, byte_len);
        assert!(entry.cpu_range().is_none(), "{address:#x}/{byte_len}");
        assert_eq!(
            registry.try_insert(Arc::clone(&entry)).err(),
            Some(RegistryInsertError::RangeConflict)
        );
        assert!(
            registry
                .resolve_cpu_handle(D3D12_CPU_DESCRIPTOR_HANDLE { ptr: address })
                .is_none()
        );
        if address == 0 || byte_len == 0 || address.checked_add(byte_len).is_none() {
            assert!(!registry.cpu_range_available(address, byte_len));
        }
        assert!(registry.get(1).is_none());
    }
}

#[test]
fn placed_registry_range_checks_recover_from_poisoned_lock() {
    let registry = DescriptorRegistry::new();
    let result = std::thread::scope(|scope| {
        scope
            .spawn(|| {
                let _guard = registry.heaps.write().unwrap();
                panic!("poison registry lock intentionally");
            })
            .join()
    });
    assert!(result.is_err());
    assert!(registry.heaps.is_poisoned());
    let base = 0x2800_0000usize;
    assert!(registry.cpu_range_available(base, 4 * DESCRIPTOR_HANDLE_INCREMENT));
    let id = registry
        .try_insert(placed_entry(4, base))
        .expect("placed insert recovers");
    assert!(!registry.cpu_range_available(base, 4 * DESCRIPTOR_HANDLE_INCREMENT));
    assert_eq!(
        registry.try_insert(placed_entry(4, base)).err(),
        Some(RegistryInsertError::RangeConflict)
    );
    let resolved = registry
        .resolve_cpu_handle(D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: base + 2 * DESCRIPTOR_HANDLE_INCREMENT,
        })
        .expect("resolve recovers");
    assert_eq!((resolved.heap_id, resolved.slot), (id, 2));
    registry.remove(id);
    assert!(registry.cpu_range_available(base, 4 * DESCRIPTOR_HANDLE_INCREMENT));
    assert!(
        registry
            .resolve_cpu_handle(D3D12_CPU_DESCRIPTOR_HANDLE { ptr: base })
            .is_none()
    );
}

#[test]
fn try_insert_reports_id_exhaustion_and_range_conflict_precedence() {
    let registry = DescriptorRegistry::new();
    let entry = placed_entry(2, 0x3000_0000);
    registry.set_next_id_for_test(u32::MAX);
    assert_eq!(
        registry.try_insert(Arc::clone(&entry)).err(),
        Some(RegistryInsertError::IdExhausted)
    );
    registry.set_next_id_for_test(0);
    assert_eq!(
        registry.try_insert(Arc::clone(&entry)).err(),
        Some(RegistryInsertError::IdExhausted)
    );
    registry.set_next_id_for_test(1);
    let first_id = registry.try_insert(Arc::clone(&entry)).expect("first");
    registry.set_next_id_for_test(u32::MAX);
    assert_eq!(
        registry.try_insert(placed_entry(2, 0x3000_0000)).err(),
        Some(RegistryInsertError::RangeConflict)
    );
    registry.remove(first_id);
}

#[test]
fn placed_address_reuse_alias_is_deterministic() {
    let registry = DescriptorRegistry::new();
    let base = 0x7000_0400usize;
    let first = placed_entry(2, base);
    let first_id = registry.try_insert(Arc::clone(&first)).expect("first");
    let handle = D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: base + DESCRIPTOR_HANDLE_INCREMENT,
    };
    let resolved = registry.resolve_cpu_handle(handle).expect("live handle");
    assert_eq!((resolved.heap_id, resolved.slot), (first_id, 1));
    assert!(Arc::ptr_eq(&resolved.entry, &first));
    registry.remove(first_id);
    assert!(registry.resolve_cpu_handle(handle).is_none());
    let second = placed_entry(2, base);
    let second_id = registry.try_insert(Arc::clone(&second)).expect("second");
    assert_ne!(first_id, second_id);
    let aliased = registry
        .resolve_cpu_handle(handle)
        .expect("reused placement address aliases the new live heap");
    assert_eq!((aliased.heap_id, aliased.slot), (second_id, 1));
    assert!(Arc::ptr_eq(&aliased.entry, &second));
    registry.remove(second_id);
    assert!(registry.resolve_cpu_handle(handle).is_none());
}

#[test]
fn concurrent_duplicate_placement_inserts_are_atomically_unique() {
    let registry = Arc::new(DescriptorRegistry::new());
    let barrier = Arc::new(std::sync::Barrier::new(8));
    let results = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..8)
            .map(|_| {
                let registry = Arc::clone(&registry);
                let barrier = Arc::clone(&barrier);
                scope.spawn(move || {
                    let entry = placed_entry(2, 0x5000_0000);
                    barrier.wait();
                    registry.try_insert(entry)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("thread completed"))
            .collect::<Vec<_>>()
    });
    assert_eq!(results.iter().filter(|result| result.is_ok()).count(), 1);
    assert!(
        results
            .iter()
            .all(|result| matches!(result, Ok(_) | Err(RegistryInsertError::RangeConflict)))
    );
    let resolved = registry
        .resolve_cpu_handle(D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: 0x5000_0000 + DESCRIPTOR_HANDLE_INCREMENT,
        })
        .expect("winning placed range resolves");
    assert_eq!(resolved.slot, 1);
    assert!(registry.get(resolved.heap_id).is_some());
}

#[test]
fn xbox_desc_token_roundtrip_dedup_and_corruption_rejected() {
    let valid = encode_xbox_desc_token(7, 3);
    assert_eq!(valid[0], XBOX_DESC_TOKEN_MAGIC);
    assert_eq!(valid[3], 0);
    assert_eq!(
        decode_xbox_desc_token(valid),
        Some((7, 3, 7u64 | (3u64 << 32)))
    );

    // Wrong magic, zero w1/id/gen, non-zero reserved word, and corrupted checksum all reject.
    assert_eq!(decode_xbox_desc_token([0, valid[1], valid[2], 0]), None);
    assert_eq!(
        decode_xbox_desc_token([XBOX_DESC_TOKEN_MAGIC, 0, valid[2], 0]),
        None
    );
    assert_eq!(decode_xbox_desc_token(encode_xbox_desc_token(0, 1)), None);
    assert_eq!(decode_xbox_desc_token(encode_xbox_desc_token(1, 0)), None);
    assert_eq!(
        decode_xbox_desc_token([valid[0], valid[1], valid[2], 1]),
        None
    );
    assert_eq!(
        decode_xbox_desc_token([valid[0], valid[1], valid[2] ^ 1, 0]),
        None
    );

    let reg_a = DescriptorRegistry::new();
    let reg_b = DescriptorRegistry::new();
    // Views of textures: buffer views name no table entry.
    let cbv1 = Descriptor::Texture(TextureViewId::new(1, 1));
    let cbv2 = Descriptor::Texture(TextureViewId::new(2, 1));
    let uav_a = Some(UavTextureSubresource {
        base_mip: 1,
        base_layer: 2,
        layer_count: 3,
    });

    let t1 = reg_a
        .intern_xbox_token(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, cbv1, None)
        .expect("t1");
    let t1_dup = reg_a
        .intern_xbox_token(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, cbv1, None)
        .expect("t1_dup");
    assert_eq!(t1, t1_dup);

    let t2 = reg_a
        .intern_xbox_token(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, cbv2, None)
        .expect("t2");
    assert_ne!(t1, t2);

    let t3 = reg_a
        .intern_xbox_token(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, cbv1, uav_a)
        .expect("t3");
    assert_ne!(t1, t3);

    // Old token stays immutable and wrong heap type / cross-registry generation reject.
    let (id1, gen1, _) = decode_xbox_desc_token(t1).expect("decode t1");
    {
        let tbl_a = reg_a.tokens.read().unwrap();
        assert_eq!(
            tbl_a
                .resolve(id1, gen1, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
                .map(|r| r.desc),
            Some(cbv1)
        );
        assert!(
            tbl_a
                .resolve(id1, gen1, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER)
                .is_none()
        );
    }
    {
        let tbl_b = reg_b.tokens.read().unwrap();
        assert!(
            tbl_b
                .resolve(id1, gen1, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
                .is_none()
        );
    }
}

#[test]
fn scrub_texture_views_serializes_with_sync_heap_range_owned_and_placed() {
    use gantry_host_api::command::{
        Barrier, BufferCopy, BufferTextureCopy, CommandListKind, DescriptorTable, DispatchArgs,
        DrawArgs, DrawIndexedArgs, IndexBufferView, RenderPassDesc, RootConstants, RootDescriptor,
        ScissorRect, SubmitDesc, TextureCopy, VertexBufferView, Viewport,
    };
    use gantry_host_api::descriptor::{DescriptorCopy, DescriptorHeapDesc};
    use gantry_host_api::device::{AdapterInfo, DeviceInfo, Features};
    use gantry_host_api::mock::MockHost;
    use gantry_host_api::pipeline::{ComputePipelineDesc, GraphicsPipelineDesc, RootSignatureDesc};
    use gantry_host_api::resource::{
        BufferDesc, GpuAddress, MappedRange, TextureDesc, TextureUsage, TextureViewDesc,
    };
    use gantry_host_api::swapchain::{AcquiredImage, PresentResult, SwapchainDesc, SwapchainInfo};
    use gantry_host_api::{
        BufferId, CommandListId, ComputePipelineId, FenceId, GpuResult, GraphicsPipelineId,
        RootSignatureId, SwapchainId,
    };
    use std::sync::atomic::AtomicBool;
    use std::sync::mpsc;
    use std::time::Duration;

    struct GateWriteHost {
        inner: MockHost,
        pause_on_view: Mutex<Option<TextureViewId>>,
        entered_tx: Mutex<Option<mpsc::Sender<()>>>,
        release_rx: Mutex<Option<mpsc::Receiver<()>>>,
        writes: Mutex<Vec<(DescriptorHeapId, u32, Vec<Descriptor>)>>,
    }

    impl GateWriteHost {
        fn new() -> Self {
            Self {
                inner: MockHost::new(),
                pause_on_view: Mutex::new(None),
                entered_tx: Mutex::new(None),
                release_rx: Mutex::new(None),
                writes: Mutex::new(Vec::new()),
            }
        }
    }

    impl HostGpu for GateWriteHost {
        fn adapter_info(&self) -> &AdapterInfo {
            self.inner.adapter_info()
        }
        fn device_info(&self) -> DeviceInfo {
            self.inner.device_info()
        }
        fn features(&self) -> &Features {
            self.inner.features()
        }
        fn create_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
            self.inner.create_buffer(desc)
        }
        fn destroy_buffer(&self, buffer: BufferId) {
            self.inner.destroy_buffer(buffer);
        }
        fn buffer_desc(&self, buffer: BufferId) -> GpuResult<BufferDesc> {
            self.inner.buffer_desc(buffer)
        }
        fn buffer_address(&self, buffer: BufferId) -> GpuResult<GpuAddress> {
            self.inner.buffer_address(buffer)
        }
        fn map_buffer(
            &self,
            buffer: BufferId,
            offset: u64,
            size: u64,
        ) -> GpuResult<MappedRange<'_>> {
            self.inner.map_buffer(buffer, offset, size)
        }
        fn unmap_buffer(&self, range: MappedRange<'_>) {
            self.inner.unmap_buffer(range);
        }
        fn create_texture(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
            self.inner.create_texture(desc)
        }
        fn destroy_texture(&self, texture: TextureId) {
            self.inner.destroy_texture(texture);
        }
        fn texture_desc(&self, texture: TextureId) -> GpuResult<TextureDesc> {
            self.inner.texture_desc(texture)
        }
        fn create_texture_view(&self, desc: &TextureViewDesc) -> GpuResult<TextureViewId> {
            self.inner.create_texture_view(desc)
        }
        fn destroy_texture_view(&self, view: TextureViewId) {
            self.inner.destroy_texture_view(view);
        }
        fn create_descriptor_heap(&self, desc: &DescriptorHeapDesc) -> GpuResult<DescriptorHeapId> {
            self.inner.create_descriptor_heap(desc)
        }
        fn destroy_descriptor_heap(&self, heap: DescriptorHeapId) {
            self.inner.destroy_descriptor_heap(heap);
        }
        fn write_descriptors(
            &self,
            heap: DescriptorHeapId,
            first_slot: u32,
            descriptors: &[Descriptor],
        ) -> GpuResult<()> {
            let should_pause = self.pause_on_view.lock().unwrap().is_some_and(|v| {
                descriptors
                    .iter()
                    .any(|d| matches!(*d, Descriptor::Texture(id) if id == v))
            });
            if should_pause {
                let _ = self.pause_on_view.lock().unwrap().take();
                if let Some(tx) = self.entered_tx.lock().unwrap().take() {
                    let _ = tx.send(());
                }
                if let Some(rx) = self.release_rx.lock().unwrap().take() {
                    let _ = rx.recv_timeout(Duration::from_secs(5));
                }
            }
            self.writes
                .lock()
                .unwrap()
                .push((heap, first_slot, descriptors.to_vec()));
            self.inner.write_descriptors(heap, first_slot, descriptors)
        }
        fn descriptors_written(&self, range: DescriptorRange) {
            self.inner.descriptors_written(range);
        }
        fn copy_descriptors(&self, copies: &[DescriptorCopy]) -> GpuResult<()> {
            self.inner.copy_descriptors(copies)
        }
        fn create_root_signature(
            &self,
            desc: &RootSignatureDesc<'_>,
        ) -> GpuResult<RootSignatureId> {
            self.inner.create_root_signature(desc)
        }
        fn destroy_root_signature(&self, signature: RootSignatureId) {
            self.inner.destroy_root_signature(signature);
        }
        fn create_graphics_pipeline(
            &self,
            desc: &GraphicsPipelineDesc<'_>,
        ) -> GpuResult<GraphicsPipelineId> {
            self.inner.create_graphics_pipeline(desc)
        }
        fn destroy_graphics_pipeline(&self, pipeline: GraphicsPipelineId) {
            self.inner.destroy_graphics_pipeline(pipeline);
        }
        fn create_compute_pipeline(
            &self,
            desc: &ComputePipelineDesc<'_>,
        ) -> GpuResult<ComputePipelineId> {
            self.inner.create_compute_pipeline(desc)
        }
        fn destroy_compute_pipeline(&self, pipeline: ComputePipelineId) {
            self.inner.destroy_compute_pipeline(pipeline);
        }
        fn create_command_list(&self, kind: CommandListKind) -> GpuResult<CommandListId> {
            self.inner.create_command_list(kind)
        }
        fn destroy_command_list(&self, list: CommandListId) {
            self.inner.destroy_command_list(list);
        }
        fn begin_command_list(&self, list: CommandListId) -> GpuResult<()> {
            self.inner.begin_command_list(list)
        }
        fn end_command_list(&self, list: CommandListId) -> GpuResult<()> {
            self.inner.end_command_list(list)
        }
        fn reset_command_list(&self, list: CommandListId) -> GpuResult<()> {
            self.inner.reset_command_list(list)
        }
        fn barriers(&self, list: CommandListId, barriers: &[Barrier]) -> GpuResult<()> {
            self.inner.barriers(list, barriers)
        }
        fn copy_buffer(&self, list: CommandListId, copy: &BufferCopy) -> GpuResult<()> {
            self.inner.copy_buffer(list, copy)
        }
        fn copy_texture(&self, list: CommandListId, copy: &TextureCopy) -> GpuResult<()> {
            self.inner.copy_texture(list, copy)
        }
        fn copy_buffer_to_texture(
            &self,
            list: CommandListId,
            copy: &BufferTextureCopy,
        ) -> GpuResult<()> {
            self.inner.copy_buffer_to_texture(list, copy)
        }
        fn copy_texture_to_buffer(
            &self,
            list: CommandListId,
            copy: &BufferTextureCopy,
        ) -> GpuResult<()> {
            self.inner.copy_texture_to_buffer(list, copy)
        }
        fn clear_render_target(
            &self,
            list: CommandListId,
            view: TextureViewId,
            color: [f32; 4],
        ) -> GpuResult<()> {
            self.inner.clear_render_target(list, view, color)
        }
        fn clear_depth_stencil(
            &self,
            list: CommandListId,
            view: TextureViewId,
            depth: f32,
            stencil: u8,
        ) -> GpuResult<()> {
            self.inner.clear_depth_stencil(list, view, depth, stencil)
        }
        fn begin_render_pass(
            &self,
            list: CommandListId,
            desc: &RenderPassDesc<'_>,
        ) -> GpuResult<()> {
            self.inner.begin_render_pass(list, desc)
        }
        fn end_render_pass(&self, list: CommandListId) -> GpuResult<()> {
            self.inner.end_render_pass(list)
        }
        fn set_viewports(&self, list: CommandListId, viewports: &[Viewport]) -> GpuResult<()> {
            self.inner.set_viewports(list, viewports)
        }
        fn set_scissors(&self, list: CommandListId, scissors: &[ScissorRect]) -> GpuResult<()> {
            self.inner.set_scissors(list, scissors)
        }
        fn bind_graphics_pipeline(
            &self,
            list: CommandListId,
            pipeline: GraphicsPipelineId,
        ) -> GpuResult<()> {
            self.inner.bind_graphics_pipeline(list, pipeline)
        }
        fn bind_compute_pipeline(
            &self,
            list: CommandListId,
            pipeline: ComputePipelineId,
        ) -> GpuResult<()> {
            self.inner.bind_compute_pipeline(list, pipeline)
        }
        fn set_root_constants(&self, list: CommandListId, rc: RootConstants<'_>) -> GpuResult<()> {
            self.inner.set_root_constants(list, rc)
        }
        fn set_root_descriptor(&self, list: CommandListId, rd: RootDescriptor) -> GpuResult<()> {
            self.inner.set_root_descriptor(list, rd)
        }
        fn set_descriptor_table(
            &self,
            list: CommandListId,
            table: DescriptorTable<'_>,
        ) -> GpuResult<()> {
            self.inner.set_descriptor_table(list, table)
        }
        fn set_vertex_buffers(
            &self,
            list: CommandListId,
            first: u32,
            views: &[VertexBufferView],
        ) -> GpuResult<()> {
            self.inner.set_vertex_buffers(list, first, views)
        }
        fn set_index_buffer(&self, list: CommandListId, view: IndexBufferView) -> GpuResult<()> {
            self.inner.set_index_buffer(list, view)
        }
        fn draw(&self, list: CommandListId, args: DrawArgs) -> GpuResult<()> {
            self.inner.draw(list, args)
        }
        fn draw_indexed(&self, list: CommandListId, args: DrawIndexedArgs) -> GpuResult<()> {
            self.inner.draw_indexed(list, args)
        }
        fn dispatch(&self, list: CommandListId, args: DispatchArgs) -> GpuResult<()> {
            self.inner.dispatch(list, args)
        }
        fn create_fence(&self, initial_value: u64) -> GpuResult<FenceId> {
            self.inner.create_fence(initial_value)
        }
        fn destroy_fence(&self, fence: FenceId) {
            self.inner.destroy_fence(fence);
        }
        fn fence_value(&self, fence: FenceId) -> GpuResult<u64> {
            self.inner.fence_value(fence)
        }
        fn wait_fence(&self, fence: FenceId, value: u64, timeout_ns: Option<u64>) -> GpuResult<()> {
            self.inner.wait_fence(fence, value, timeout_ns)
        }
        fn submit(&self, desc: &SubmitDesc<'_>) -> GpuResult<()> {
            self.inner.submit(desc)
        }
        fn wait_idle(&self) -> GpuResult<()> {
            self.inner.wait_idle()
        }
        fn create_swapchain(&self, desc: &SwapchainDesc) -> GpuResult<SwapchainId> {
            self.inner.create_swapchain(desc)
        }
        fn destroy_swapchain(&self, swapchain: SwapchainId) {
            self.inner.destroy_swapchain(swapchain);
        }
        fn swapchain_info(&self, swapchain: SwapchainId) -> GpuResult<SwapchainInfo> {
            self.inner.swapchain_info(swapchain)
        }
        fn acquire_next_image(
            &self,
            swapchain: SwapchainId,
            timeout_ns: Option<u64>,
        ) -> GpuResult<AcquiredImage> {
            self.inner.acquire_next_image(swapchain, timeout_ns)
        }
        fn present(
            &self,
            swapchain: SwapchainId,
            image: AcquiredImage,
        ) -> GpuResult<PresentResult> {
            self.inner.present(swapchain, image)
        }
        fn resize_swapchain(
            &self,
            swapchain: SwapchainId,
            width: u32,
            height: u32,
        ) -> GpuResult<SwapchainInfo> {
            self.inner.resize_swapchain(swapchain, width, height)
        }
    }

    let null_desc = Descriptor::Buffer(BufferView::raw(0, 0));
    let tex_desc = TextureDesc::texture_2d(
        2,
        2,
        Format::R8G8B8A8Unorm,
        TextureUsage {
            sampled: true,
            ..TextureUsage::NONE
        },
    );

    for is_placed in [false, true] {
        let host = Arc::new(GateWriteHost::new());
        let host_dyn: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
        let registry = Arc::new(DescriptorRegistry::new());
        let tex = host.create_texture(&tex_desc).unwrap();
        let view = host
            .create_texture_view(&TextureViewDesc::level_zero(tex, Format::R8G8B8A8Unorm))
            .unwrap();
        let token_words = registry
            .intern_xbox_token(
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                Descriptor::Texture(view),
                None,
            )
            .expect("token");

        #[repr(C, align(32))]
        struct AlignedTokens([u64; 16]);

        let placed_buf = if is_placed {
            let mut mem = Box::new(AlignedTokens([0u64; 16]));
            mem.0[0] = token_words[0];
            mem.0[1] = token_words[1];
            mem.0[2] = token_words[2];
            mem.0[3] = token_words[3];
            let addr = mem.0.as_ptr() as usize;
            let byte_len = std::mem::size_of::<AlignedTokens>();
            registry.set_memory_hooks(
                Some(Arc::new(move |query_addr| {
                    (query_addr >= addr && query_addr < addr + byte_len).then_some(
                        crate::exports::GuestVirtualAllocation {
                            allocation_base: addr,
                            allocation_size: byte_len,
                            region_base: addr,
                            region_size: byte_len,
                            committed: true,
                            protection: 0x04,
                            is_physical: false,
                        },
                    )
                })),
                None,
            );
            Some((mem, addr, byte_len))
        } else {
            None
        };

        let host_heap = host
            .create_descriptor_heap(&DescriptorHeapDesc {
                kind: gantry_host_api::descriptor::DescriptorKind::ShaderResourceView,
                count: 4,
                shader_visible: true,
            })
            .unwrap();
        let entry = if let Some((_, addr, byte_len)) = placed_buf.as_ref() {
            Arc::new(HeapEntry {
                order: crate::heap::SlotOrder::default(),
                desc: D3D12_DESCRIPTOR_HEAP_DESC {
                    ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    num_descriptors: 4,
                    flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    node_mask: 0,
                },
                host_heap: Some(Arc::new(
                    crate::host_handle::OwnedDescriptorHeap::new_detached(
                        Arc::clone(&host_dyn),
                        host_heap,
                    ),
                )),
                slots: RwLock::new(vec![CpuDescriptorSlot::Empty; 4]),
                texture_view_slots: Default::default(),
                buffer_bda_slots: Default::default(),
                uav_subresources: Default::default(),
                buffer_view_meta: Default::default(),
                last_reconciled_shadow_gen: AtomicU64::new(0),
                last_synced: vec![0u64; 4].into(),
                cpu_backing: HeapCpuBacking::Placed(PlacementBacking {
                    address: *addr,
                    byte_len: *byte_len,
                }),
                com_ptr: AtomicUsize::new(0),
                tracking: Default::default(),
            })
        } else {
            let (storage, slots) = try_alloc_descriptor_heap_storage(4).unwrap();
            storage.first().unwrap().write_words(token_words);
            Arc::new(HeapEntry {
                order: crate::heap::SlotOrder::default(),
                desc: D3D12_DESCRIPTOR_HEAP_DESC {
                    ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    num_descriptors: 4,
                    flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    node_mask: 0,
                },
                host_heap: Some(Arc::new(
                    crate::host_handle::OwnedDescriptorHeap::new_detached(
                        Arc::clone(&host_dyn),
                        host_heap,
                    ),
                )),
                slots: RwLock::new(slots),
                texture_view_slots: Default::default(),
                buffer_bda_slots: Default::default(),
                uav_subresources: Default::default(),
                buffer_view_meta: Default::default(),
                last_reconciled_shadow_gen: AtomicU64::new(0),
                last_synced: vec![0u64; 4].into(),
                cpu_backing: HeapCpuBacking::Owned(OwnedHeapBacking::Heap(storage)),
                com_ptr: AtomicUsize::new(0),
                tracking: Default::default(),
            })
        };
        registry.insert(Arc::clone(&entry)).expect("insert");

        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        *host.pause_on_view.lock().unwrap() = Some(view);
        *host.entered_tx.lock().unwrap() = Some(entered_tx);
        *host.release_rx.lock().unwrap() = Some(release_rx);

        let reg_sync = Arc::clone(&registry);
        let host_sync = Arc::clone(&host_dyn);
        let entry_sync = Arc::clone(&entry);
        let sync_thread = std::thread::spawn(move || {
            reg_sync.sync_heap_range(&*host_sync, &entry_sync, 0, 1, "test_sync");
        });

        entered_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("sync_heap_range entered write_descriptors");

        let scrub_done = Arc::new(AtomicBool::new(false));
        let scrub_done_bg = Arc::clone(&scrub_done);
        let reg_scrub = Arc::clone(&registry);
        let host_scrub = Arc::clone(&host_dyn);
        let dead = HashSet::from([view]);
        let scrub_thread = std::thread::spawn(move || {
            let n = reg_scrub.scrub_texture_views(&*host_scrub, &dead);
            scrub_done_bg.store(true, Ordering::Release);
            n
        });

        std::thread::sleep(Duration::from_millis(50));
        assert!(
            !scrub_done.load(Ordering::Acquire),
            "scrub_texture_views must block while sync_heap_range holds scrub_gate.read (placed={is_placed})"
        );

        release_tx.send(()).unwrap();
        sync_thread.join().unwrap();
        let scrubbed = scrub_thread.join().unwrap();
        assert_eq!(scrubbed, 1, "placed={is_placed}");
        assert_eq!(
            entry.slots.read().unwrap()[0],
            CpuDescriptorSlot::Shader(null_desc),
            "placed={is_placed}"
        );
        assert_eq!(entry.last_synced.get(0).unwrap(), 0, "placed={is_placed}");

        // Last host write for slot 0 must be null_desc, never the dead view.
        let writes_before = host.writes.lock().unwrap().len();
        assert_eq!(
            host.writes.lock().unwrap().last().unwrap().2,
            vec![null_desc],
            "placed={is_placed}"
        );

        // Re-running sync_heap_range (even with the dead token still present in Placed RAM)
        // must never re-write the dead TextureViewId.
        registry.sync_heap_range(&*host_dyn, &entry, 0, 1, "test_resync");
        assert_eq!(host.writes.lock().unwrap().len(), writes_before);
        assert_eq!(
            entry.slots.read().unwrap()[0],
            CpuDescriptorSlot::Shader(null_desc),
            "placed={is_placed}"
        );
        drop(placed_buf);
    }
}

#[test]
fn scrub_texture_views_covers_detached_cbv_srv_uav_heap_and_prunes_dead_weak() {
    use gantry_host_api::mock::MockHost;
    use gantry_host_api::resource::{TextureDesc, TextureUsage, TextureViewDesc};

    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let registry = DescriptorRegistry::new();
    let tex = host
        .create_texture(&TextureDesc::texture_2d(
            2,
            2,
            Format::R8G8B8A8Unorm,
            TextureUsage {
                sampled: true,
                ..TextureUsage::NONE
            },
        ))
        .unwrap();
    let view = host
        .create_texture_view(&TextureViewDesc::level_zero(tex, Format::R8G8B8A8Unorm))
        .unwrap();

    let entry = new_test_heap_entry(&host, 4);
    let id = registry.insert(Arc::clone(&entry)).expect("insert");
    entry.set_slot_tracked(0, CpuDescriptorSlot::Shader(Descriptor::Texture(view)));
    registry.remove(id);
    assert!(registry.get(id).is_none());

    let dead = HashSet::from([view]);
    assert_eq!(registry.scrub_texture_views(&*host, &dead), 1);
    assert_eq!(
        entry.slots.read().unwrap()[0],
        CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView::raw(0, 0)))
    );

    drop(entry);
    let replacement = new_test_heap_entry(&host, 4);
    let _ = registry.insert(replacement).expect("insert replacement");
    assert_eq!(registry.all_cbv_srv_uav_heaps.lock().unwrap().len(), 1);
}

#[test]
fn reverse_index_scrub_and_token_invalidation_on_large_heap_with_overwrites_and_copy() {
    use crate::device::DeviceOrigin;
    use crate::device::descriptors::{DescriptorCopyChunk, copy_host_descriptor_chunks};
    use gantry_host_api::mock::MockHost;
    use gantry_host_api::resource::{TextureDesc, TextureUsage, TextureViewDesc};

    const HEAP_SLOTS: u32 = 65_536;
    const TOKEN_COUNT: usize = 10_000;

    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let registry = DescriptorRegistry::new();

    let make_view = || {
        let tex = host
            .create_texture(&TextureDesc::texture_2d(
                2,
                2,
                Format::R8G8B8A8Unorm,
                TextureUsage {
                    sampled: true,
                    ..TextureUsage::NONE
                },
            ))
            .unwrap();
        host.create_texture_view(&TextureViewDesc::level_zero(tex, Format::R8G8B8A8Unorm))
            .unwrap()
    };

    let v_dead = make_view();
    let v_overwrite = make_view();
    let v_copied = make_view();

    let src = new_test_heap_entry(&host, 8);
    let dst = new_test_heap_entry(&host, 64);
    let big = test_entry(HEAP_SLOTS);
    registry.insert(Arc::clone(&src)).expect("insert src");
    registry.insert(Arc::clone(&dst)).expect("insert dst");
    registry.insert(Arc::clone(&big)).expect("insert big");

    // Place v_dead in slots 10, 11, and 60_000 of the 65,536-slot heap; overwrite slot 11 with
    // v_overwrite so the reverse index must stop tracking v_dead at slot 11 while keeping slots
    // 10 and 60_000.
    big.set_slot_tracked(10, CpuDescriptorSlot::Shader(Descriptor::Texture(v_dead)));
    big.set_slot_tracked(11, CpuDescriptorSlot::Shader(Descriptor::Texture(v_dead)));
    big.set_slot_tracked(
        60_000,
        CpuDescriptorSlot::Shader(Descriptor::Texture(v_dead)),
    );
    big.set_slot_tracked(
        11,
        CpuDescriptorSlot::Shader(Descriptor::Texture(v_overwrite)),
    );

    // Copy v_copied into slot 32 of `dst` via CopyDescriptors path, then overwrite slot 32 with
    // v_dead via CopyDescriptors to verify reverse index tracks copies and overwrites.
    src.set_slot_tracked(0, CpuDescriptorSlot::Shader(Descriptor::Texture(v_copied)));
    src.set_slot_tracked(1, CpuDescriptorSlot::Shader(Descriptor::Texture(v_dead)));
    let copy_v_copied = vec![DescriptorCopyChunk {
        dst_entry: Arc::clone(&dst),
        dst_slot: 32,
        src_entry: Arc::clone(&src),
        src_slot: 0,
        count: 1,
    }];
    assert!(copy_host_descriptor_chunks(
        &*host,
        &registry,
        DeviceOrigin::Windows,
        &copy_v_copied,
        1
    ));
    assert_eq!(
        dst.texture_view_slots
            .read()
            .unwrap()
            .get(&v_copied)
            .map(super::storage::SlotSet::len),
        Some(1)
    );
    let overwrite_copy = vec![DescriptorCopyChunk {
        dst_entry: Arc::clone(&dst),
        dst_slot: 32,
        src_entry: Arc::clone(&src),
        src_slot: 1,
        count: 1,
    }];
    assert!(copy_host_descriptor_chunks(
        &*host,
        &registry,
        DeviceOrigin::Windows,
        &overwrite_copy,
        1
    ));
    assert!(
        !dst.texture_view_slots
            .read()
            .unwrap()
            .contains_key(&v_copied),
        "overwritten slot must be removed from v_copied reverse index"
    );

    // Intern many unrelated buffer tokens plus one token for v_dead.
    for i in 0..TOKEN_COUNT {
        let bv = BufferView::raw((i as u64 + 1) * 256, 256);
        let _ = registry
            .intern_xbox_token(
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                Descriptor::Buffer(bv),
                None,
            )
            .expect("intern buffer token");
    }
    let dead_token = registry
        .intern_xbox_token(
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            Descriptor::Texture(v_dead),
            None,
        )
        .expect("intern dead view token");
    let (tok_id, tok_gen, _) = decode_xbox_desc_token(dead_token).expect("decode dead token");
    assert!(
        registry
            .tokens
            .read()
            .unwrap()
            .resolve(tok_id, tok_gen, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
            .is_some()
    );

    // CPU-only token invalidation must clear v_dead token without touching heap slots.
    let dead = HashSet::from([v_dead]);
    assert_eq!(registry.invalidate_texture_view_tokens(&dead), 1);
    assert!(
        registry
            .tokens
            .read()
            .unwrap()
            .resolve(tok_id, tok_gen, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
            .is_none()
    );
    assert_eq!(
        big.slots.read().unwrap()[10],
        CpuDescriptorSlot::Shader(Descriptor::Texture(v_dead))
    );

    // Scrubbing dead view must hit src[1], dst[32], and big[10, 60_000] = 4 slots without scanning
    // all 65,536 slots, leaving big[11] (v_overwrite) untouched.
    let null_slot = CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView::raw(0, 0)));
    assert_eq!(registry.scrub_texture_views(&*host, &dead), 4);
    assert_eq!(src.slots.read().unwrap()[1], null_slot);
    assert_eq!(dst.slots.read().unwrap()[32], null_slot);
    assert_eq!(big.slots.read().unwrap()[10], CpuDescriptorSlot::Empty);
    assert_eq!(big.slots.read().unwrap()[60_000], CpuDescriptorSlot::Empty);
    assert_eq!(
        big.slots.read().unwrap()[11],
        CpuDescriptorSlot::Shader(Descriptor::Texture(v_overwrite))
    );
    assert!(!big.texture_view_slots.read().unwrap().contains_key(&v_dead));
    assert!(!dst.texture_view_slots.read().unwrap().contains_key(&v_dead));
}

#[test]
fn post_eviction_sync_resolves_invalidated_token_and_zeroed_slot_without_resurrection() {
    use gantry_host_api::descriptor::DescriptorHeapDesc;
    use gantry_host_api::mock::MockHost;
    use gantry_host_api::resource::{TextureDesc, TextureUsage, TextureViewDesc};

    let null_desc = Descriptor::Buffer(BufferView::raw(0, 0));
    let null_slot = CpuDescriptorSlot::Shader(null_desc);
    let tex_desc = TextureDesc::texture_2d(
        2,
        2,
        Format::R8G8B8A8Unorm,
        TextureUsage {
            sampled: true,
            ..TextureUsage::NONE
        },
    );

    #[repr(C, align(32))]
    struct AlignedTokens([u64; 16]);

    for is_placed in [false, true] {
        for zero_after_evict in [false, true] {
            let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
            let registry = Arc::new(DescriptorRegistry::new());
            let tex = host.create_texture(&tex_desc).unwrap();
            let view = host
                .create_texture_view(&TextureViewDesc::level_zero(tex, Format::R8G8B8A8Unorm))
                .unwrap();
            let view_desc = Descriptor::Texture(view);
            let token_words = registry
                .intern_xbox_token(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, view_desc, None)
                .expect("token");
            let (_, _, packed_w1) = decode_xbox_desc_token(token_words).expect("decode");

            let placed_buf = if is_placed {
                let mut mem = Box::new(AlignedTokens([0u64; 16]));
                mem.0[..4].copy_from_slice(&token_words);
                let addr = mem.0.as_ptr() as usize;
                let byte_len = size_of::<AlignedTokens>();
                registry.set_memory_hooks(
                    Some(Arc::new(move |query_addr| {
                        (query_addr >= addr && query_addr < addr + byte_len).then_some(
                            crate::exports::GuestVirtualAllocation {
                                allocation_base: addr,
                                allocation_size: byte_len,
                                region_base: addr,
                                region_size: byte_len,
                                committed: true,
                                protection: 0x04,
                                is_physical: false,
                            },
                        )
                    })),
                    None,
                );
                Some((mem, addr, byte_len))
            } else {
                None
            };

            let host_heap = host
                .create_descriptor_heap(&DescriptorHeapDesc {
                    kind: gantry_host_api::descriptor::DescriptorKind::ShaderResourceView,
                    count: 4,
                    shader_visible: true,
                })
                .unwrap();
            let entry = if let Some((_, addr, byte_len)) = placed_buf.as_ref() {
                Arc::new(HeapEntry {
                    order: crate::heap::SlotOrder::default(),
                    desc: D3D12_DESCRIPTOR_HEAP_DESC {
                        ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                        num_descriptors: 4,
                        flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        node_mask: 0,
                    },
                    host_heap: Some(Arc::new(
                        crate::host_handle::OwnedDescriptorHeap::new_detached(
                            Arc::clone(&host),
                            host_heap,
                        ),
                    )),
                    slots: RwLock::new(vec![CpuDescriptorSlot::Empty; 4]),
                    texture_view_slots: Default::default(),
                    buffer_bda_slots: Default::default(),
                    uav_subresources: Default::default(),
                    buffer_view_meta: Default::default(),
                    last_reconciled_shadow_gen: AtomicU64::new(0),
                    last_synced: vec![packed_w1, 0, 0, 0].into(),
                    cpu_backing: HeapCpuBacking::Placed(PlacementBacking {
                        address: *addr,
                        byte_len: *byte_len,
                    }),
                    com_ptr: AtomicUsize::new(0),
                    tracking: Default::default(),
                })
            } else {
                let (storage, slots) = try_alloc_descriptor_heap_storage(4).unwrap();
                storage[0].write_words(token_words);
                Arc::new(HeapEntry {
                    order: crate::heap::SlotOrder::default(),
                    desc: D3D12_DESCRIPTOR_HEAP_DESC {
                        ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                        num_descriptors: 4,
                        flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        node_mask: 0,
                    },
                    host_heap: Some(Arc::new(
                        crate::host_handle::OwnedDescriptorHeap::new_detached(
                            Arc::clone(&host),
                            host_heap,
                        ),
                    )),
                    slots: RwLock::new(slots),
                    texture_view_slots: Default::default(),
                    buffer_bda_slots: Default::default(),
                    uav_subresources: Default::default(),
                    buffer_view_meta: Default::default(),
                    last_reconciled_shadow_gen: AtomicU64::new(0),
                    last_synced: vec![packed_w1, 0, 0, 0].into(),
                    cpu_backing: HeapCpuBacking::Owned(OwnedHeapBacking::Heap(storage)),
                    com_ptr: AtomicUsize::new(0),
                    tracking: Default::default(),
                })
            };
            entry.set_slot_tracked(0, CpuDescriptorSlot::Shader(view_desc));
            registry.insert(Arc::clone(&entry)).expect("insert");

            // Evict: poisons `last_synced`, invalidates token, records retired view, leaves mirror
            // intact for reap-time scrub.
            let dead = HashSet::from([view]);
            assert_eq!(registry.invalidate_texture_view_tokens(&dead), 1);
            assert!(registry.is_texture_view_retired(view));
            assert_eq!(
                entry.last_synced.get(0).unwrap(),
                super::registry::RETIRED_LAST_SYNCED_SENTINEL,
                "placed={is_placed} zero={zero_after_evict}"
            );
            assert_eq!(
                entry.slots.read().unwrap()[0],
                CpuDescriptorSlot::Shader(view_desc),
                "placed={is_placed} zero={zero_after_evict}"
            );
            assert!(
                registry
                    .intern_xbox_token(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, view_desc, None)
                    .is_none()
            );

            if zero_after_evict {
                match &entry.cpu_backing {
                    HeapCpuBacking::Owned(OwnedHeapBacking::Heap(storage)) => {
                        storage[0].write_words([0; 4]);
                    }
                    HeapCpuBacking::Placed(backing) => {
                        let ptr = backing.address as *mut [u64; 4];
                        // SAFETY: `placed_buf` keeps the aligned 4-slot buffer alive and writable.
                        unsafe {
                            ptr.write([0; 4]);
                        }
                    }
                    HeapCpuBacking::Owned(OwnedHeapBacking::Watched { .. }) => unreachable!(),
                }
            }

            // Post-eviction `sync_heap_range` must resolve the slot to null_desc and record what
            // it judged: the retired token while the slot still holds it, else 0.
            registry.sync_heap_range(&*host, &entry, 0, 1, "post_evict");
            assert_eq!(
                entry.slots.read().unwrap()[0],
                null_slot,
                "placed={is_placed} zero={zero_after_evict}"
            );
            let judged = if zero_after_evict { 0 } else { packed_w1 };
            assert_eq!(
                entry.last_synced.get(0).unwrap(),
                judged,
                "placed={is_placed} zero={zero_after_evict}"
            );
            assert!(
                !entry.texture_view_slots.read().unwrap().contains_key(&view),
                "placed={is_placed} zero={zero_after_evict}"
            );

            // Clearing after destroy bounds `retired_texture_views`.
            registry.clear_retired_texture_views([view]);
            assert_eq!(registry.retired_texture_view_count(), 0);
            drop(placed_buf);
        }
    }
}

#[test]
fn a_token_the_registry_does_not_know_is_judged_once_until_the_slot_changes() {
    use gantry_host_api::descriptor::{DescriptorHeapDesc, DescriptorKind, SamplerDesc};
    use gantry_host_api::mock::MockHost;

    let (memory, _) = try_alloc_descriptor_heap_storage(4).expect("storage");
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let host_heap = host
        .create_descriptor_heap(&DescriptorHeapDesc {
            kind: DescriptorKind::Sampler,
            count: 4,
            shader_visible: true,
        })
        .expect("host heap");
    let mut entry = placed_entry(4, memory.as_ptr() as usize);
    {
        let entry = Arc::get_mut(&mut entry).expect("unshared");
        entry.desc.ty = D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER;
        entry.host_heap = Some(Arc::new(
            crate::host_handle::OwnedDescriptorHeap::new_detached(Arc::clone(&host), host_heap),
        ));
        entry.last_synced = vec![0; 4].into();
    }
    let registry = DescriptorRegistry::new();
    let address = memory.as_ptr() as usize;
    registry.set_memory_hooks(
        Some(Arc::new(move |_| {
            Some(crate::exports::GuestVirtualAllocation {
                allocation_base: address,
                allocation_size: 128,
                region_base: address,
                region_size: 128,
                committed: true,
                protection: 0x04,
                is_physical: false,
            })
        })),
        None,
    );
    let sampler = || Descriptor::Sampler(SamplerDesc::default());
    let token_of = |registry: &DescriptorRegistry| {
        registry
            .intern_xbox_token(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, sampler(), None)
            .expect("token")
    };
    // Well formed, and issued by another registry: unknown to this one.
    let foreign = token_of(&DescriptorRegistry::new());
    let own = token_of(&registry);
    assert_ne!(foreign, own);
    let synced = || entry.last_synced.get(0).unwrap();
    let sync = || registry.sync_heap_range(&*host, &entry, 0, 4, "test");
    let candidates = || {
        let (mut changed, mut cleared) = (Vec::new(), Vec::new());
        DescriptorRegistry::collect_slot_changes(
            memory.as_ptr().cast::<[AtomicU64; 4]>(),
            0,
            4,
            entry.last_synced.as_slice(),
            false,
            &mut changed,
            &mut cleared,
        );
        changed.len() + cleared.len()
    };

    memory[0].write_words(foreign);
    assert_eq!(candidates(), 1);
    assert!(sync());
    assert_eq!(synced(), foreign[1]);
    assert_eq!(entry.slots.read().unwrap()[0], CpuDescriptorSlot::Empty);
    // The same token does not differ any more.
    assert_eq!(candidates(), 0);
    // A change of the slot does.
    memory[0].write_words([0; 4]);
    assert_eq!(candidates(), 1);
    assert!(sync());
    assert_eq!(synced(), 0);
    memory[0].write_words(own);
    assert!(sync());
    assert_eq!(synced(), own[1]);
    assert_eq!(
        entry.slots.read().unwrap()[0],
        CpuDescriptorSlot::Shader(sampler())
    );
}

#[test]
fn copy_descriptors_skips_retired_slots_and_preserves_live_neighbors() {
    use crate::device::DeviceOrigin;
    use crate::device::descriptors::{DescriptorCopyChunk, copy_host_descriptor_chunks};
    use gantry_host_api::command::{
        Barrier, BufferCopy, BufferTextureCopy, CommandListKind, DescriptorTable, DispatchArgs,
        DrawArgs, DrawIndexedArgs, IndexBufferView, RenderPassDesc, RootConstants, RootDescriptor,
        ScissorRect, SubmitDesc, TextureCopy, VertexBufferView, Viewport,
    };
    use gantry_host_api::descriptor::{DescriptorCopy, DescriptorHeapDesc};
    use gantry_host_api::device::{AdapterInfo, DeviceInfo, Features};
    use gantry_host_api::mock::MockHost;
    use gantry_host_api::pipeline::{ComputePipelineDesc, GraphicsPipelineDesc, RootSignatureDesc};
    use gantry_host_api::resource::{
        BufferDesc, GpuAddress, MappedRange, TextureDesc, TextureUsage, TextureViewDesc,
    };
    use gantry_host_api::swapchain::{AcquiredImage, PresentResult, SwapchainDesc, SwapchainInfo};
    use gantry_host_api::{
        BufferId, CommandListId, ComputePipelineId, FenceId, GpuResult, GraphicsPipelineId,
        RootSignatureId, SwapchainId,
    };

    struct CopyRecordingHost {
        inner: MockHost,
        copies: Mutex<Vec<Vec<DescriptorCopy>>>,
        writes: Mutex<Vec<(DescriptorHeapId, u32, Vec<Descriptor>)>>,
    }

    impl HostGpu for CopyRecordingHost {
        fn adapter_info(&self) -> &AdapterInfo {
            self.inner.adapter_info()
        }
        fn device_info(&self) -> DeviceInfo {
            self.inner.device_info()
        }
        fn features(&self) -> &Features {
            self.inner.features()
        }
        fn create_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
            self.inner.create_buffer(desc)
        }
        fn destroy_buffer(&self, buffer: BufferId) {
            self.inner.destroy_buffer(buffer);
        }
        fn buffer_desc(&self, buffer: BufferId) -> GpuResult<BufferDesc> {
            self.inner.buffer_desc(buffer)
        }
        fn buffer_address(&self, buffer: BufferId) -> GpuResult<GpuAddress> {
            self.inner.buffer_address(buffer)
        }
        fn map_buffer(
            &self,
            buffer: BufferId,
            offset: u64,
            size: u64,
        ) -> GpuResult<MappedRange<'_>> {
            self.inner.map_buffer(buffer, offset, size)
        }
        fn unmap_buffer(&self, range: MappedRange<'_>) {
            self.inner.unmap_buffer(range);
        }
        fn create_texture(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
            self.inner.create_texture(desc)
        }
        fn destroy_texture(&self, texture: TextureId) {
            self.inner.destroy_texture(texture);
        }
        fn texture_desc(&self, texture: TextureId) -> GpuResult<TextureDesc> {
            self.inner.texture_desc(texture)
        }
        fn create_texture_view(&self, desc: &TextureViewDesc) -> GpuResult<TextureViewId> {
            self.inner.create_texture_view(desc)
        }
        fn destroy_texture_view(&self, view: TextureViewId) {
            self.inner.destroy_texture_view(view);
        }
        fn create_descriptor_heap(&self, desc: &DescriptorHeapDesc) -> GpuResult<DescriptorHeapId> {
            self.inner.create_descriptor_heap(desc)
        }
        fn destroy_descriptor_heap(&self, heap: DescriptorHeapId) {
            self.inner.destroy_descriptor_heap(heap);
        }
        fn write_descriptors(
            &self,
            heap: DescriptorHeapId,
            first_slot: u32,
            descriptors: &[Descriptor],
        ) -> GpuResult<()> {
            self.writes
                .lock()
                .unwrap()
                .push((heap, first_slot, descriptors.to_vec()));
            self.inner.write_descriptors(heap, first_slot, descriptors)
        }
        fn descriptors_written(&self, range: DescriptorRange) {
            self.inner.descriptors_written(range);
        }
        fn copy_descriptors(&self, copies: &[DescriptorCopy]) -> GpuResult<()> {
            self.copies.lock().unwrap().push(copies.to_vec());
            self.inner.copy_descriptors(copies)
        }
        fn create_root_signature(
            &self,
            desc: &RootSignatureDesc<'_>,
        ) -> GpuResult<RootSignatureId> {
            self.inner.create_root_signature(desc)
        }
        fn destroy_root_signature(&self, signature: RootSignatureId) {
            self.inner.destroy_root_signature(signature);
        }
        fn create_graphics_pipeline(
            &self,
            desc: &GraphicsPipelineDesc<'_>,
        ) -> GpuResult<GraphicsPipelineId> {
            self.inner.create_graphics_pipeline(desc)
        }
        fn destroy_graphics_pipeline(&self, pipeline: GraphicsPipelineId) {
            self.inner.destroy_graphics_pipeline(pipeline);
        }
        fn create_compute_pipeline(
            &self,
            desc: &ComputePipelineDesc<'_>,
        ) -> GpuResult<ComputePipelineId> {
            self.inner.create_compute_pipeline(desc)
        }
        fn destroy_compute_pipeline(&self, pipeline: ComputePipelineId) {
            self.inner.destroy_compute_pipeline(pipeline);
        }
        fn create_command_list(&self, kind: CommandListKind) -> GpuResult<CommandListId> {
            self.inner.create_command_list(kind)
        }
        fn destroy_command_list(&self, list: CommandListId) {
            self.inner.destroy_command_list(list);
        }
        fn begin_command_list(&self, list: CommandListId) -> GpuResult<()> {
            self.inner.begin_command_list(list)
        }
        fn end_command_list(&self, list: CommandListId) -> GpuResult<()> {
            self.inner.end_command_list(list)
        }
        fn reset_command_list(&self, list: CommandListId) -> GpuResult<()> {
            self.inner.reset_command_list(list)
        }
        fn barriers(&self, list: CommandListId, barriers: &[Barrier]) -> GpuResult<()> {
            self.inner.barriers(list, barriers)
        }
        fn copy_buffer(&self, list: CommandListId, copy: &BufferCopy) -> GpuResult<()> {
            self.inner.copy_buffer(list, copy)
        }
        fn copy_texture(&self, list: CommandListId, copy: &TextureCopy) -> GpuResult<()> {
            self.inner.copy_texture(list, copy)
        }
        fn copy_buffer_to_texture(
            &self,
            list: CommandListId,
            copy: &BufferTextureCopy,
        ) -> GpuResult<()> {
            self.inner.copy_buffer_to_texture(list, copy)
        }
        fn copy_texture_to_buffer(
            &self,
            list: CommandListId,
            copy: &BufferTextureCopy,
        ) -> GpuResult<()> {
            self.inner.copy_texture_to_buffer(list, copy)
        }
        fn clear_render_target(
            &self,
            list: CommandListId,
            view: TextureViewId,
            color: [f32; 4],
        ) -> GpuResult<()> {
            self.inner.clear_render_target(list, view, color)
        }
        fn clear_depth_stencil(
            &self,
            list: CommandListId,
            view: TextureViewId,
            depth: f32,
            stencil: u8,
        ) -> GpuResult<()> {
            self.inner.clear_depth_stencil(list, view, depth, stencil)
        }
        fn begin_render_pass(
            &self,
            list: CommandListId,
            desc: &RenderPassDesc<'_>,
        ) -> GpuResult<()> {
            self.inner.begin_render_pass(list, desc)
        }
        fn end_render_pass(&self, list: CommandListId) -> GpuResult<()> {
            self.inner.end_render_pass(list)
        }
        fn set_viewports(&self, list: CommandListId, viewports: &[Viewport]) -> GpuResult<()> {
            self.inner.set_viewports(list, viewports)
        }
        fn set_scissors(&self, list: CommandListId, scissors: &[ScissorRect]) -> GpuResult<()> {
            self.inner.set_scissors(list, scissors)
        }
        fn bind_graphics_pipeline(
            &self,
            list: CommandListId,
            pipeline: GraphicsPipelineId,
        ) -> GpuResult<()> {
            self.inner.bind_graphics_pipeline(list, pipeline)
        }
        fn bind_compute_pipeline(
            &self,
            list: CommandListId,
            pipeline: ComputePipelineId,
        ) -> GpuResult<()> {
            self.inner.bind_compute_pipeline(list, pipeline)
        }
        fn set_root_constants(&self, list: CommandListId, rc: RootConstants<'_>) -> GpuResult<()> {
            self.inner.set_root_constants(list, rc)
        }
        fn set_root_descriptor(&self, list: CommandListId, rd: RootDescriptor) -> GpuResult<()> {
            self.inner.set_root_descriptor(list, rd)
        }
        fn set_descriptor_table(
            &self,
            list: CommandListId,
            table: DescriptorTable<'_>,
        ) -> GpuResult<()> {
            self.inner.set_descriptor_table(list, table)
        }
        fn set_vertex_buffers(
            &self,
            list: CommandListId,
            first: u32,
            views: &[VertexBufferView],
        ) -> GpuResult<()> {
            self.inner.set_vertex_buffers(list, first, views)
        }
        fn set_index_buffer(&self, list: CommandListId, view: IndexBufferView) -> GpuResult<()> {
            self.inner.set_index_buffer(list, view)
        }
        fn draw(&self, list: CommandListId, args: DrawArgs) -> GpuResult<()> {
            self.inner.draw(list, args)
        }
        fn draw_indexed(&self, list: CommandListId, args: DrawIndexedArgs) -> GpuResult<()> {
            self.inner.draw_indexed(list, args)
        }
        fn dispatch(&self, list: CommandListId, args: DispatchArgs) -> GpuResult<()> {
            self.inner.dispatch(list, args)
        }
        fn create_fence(&self, initial_value: u64) -> GpuResult<FenceId> {
            self.inner.create_fence(initial_value)
        }
        fn destroy_fence(&self, fence: FenceId) {
            self.inner.destroy_fence(fence);
        }
        fn fence_value(&self, fence: FenceId) -> GpuResult<u64> {
            self.inner.fence_value(fence)
        }
        fn wait_fence(&self, fence: FenceId, value: u64, timeout_ns: Option<u64>) -> GpuResult<()> {
            self.inner.wait_fence(fence, value, timeout_ns)
        }
        fn submit(&self, desc: &SubmitDesc<'_>) -> GpuResult<()> {
            self.inner.submit(desc)
        }
        fn wait_idle(&self) -> GpuResult<()> {
            self.inner.wait_idle()
        }
        fn create_swapchain(&self, desc: &SwapchainDesc) -> GpuResult<SwapchainId> {
            self.inner.create_swapchain(desc)
        }
        fn destroy_swapchain(&self, swapchain: SwapchainId) {
            self.inner.destroy_swapchain(swapchain);
        }
        fn swapchain_info(&self, swapchain: SwapchainId) -> GpuResult<SwapchainInfo> {
            self.inner.swapchain_info(swapchain)
        }
        fn acquire_next_image(
            &self,
            swapchain: SwapchainId,
            timeout_ns: Option<u64>,
        ) -> GpuResult<AcquiredImage> {
            self.inner.acquire_next_image(swapchain, timeout_ns)
        }
        fn present(
            &self,
            swapchain: SwapchainId,
            image: AcquiredImage,
        ) -> GpuResult<PresentResult> {
            self.inner.present(swapchain, image)
        }
        fn resize_swapchain(
            &self,
            swapchain: SwapchainId,
            width: u32,
            height: u32,
        ) -> GpuResult<SwapchainInfo> {
            self.inner.resize_swapchain(swapchain, width, height)
        }
    }

    let null_desc = Descriptor::Buffer(BufferView::raw(0, 0));
    let null_slot = CpuDescriptorSlot::Shader(null_desc);
    let buf_desc = Descriptor::Buffer(BufferView::raw(0x1000, 64));
    let tex_desc = TextureDesc::texture_2d(
        2,
        2,
        Format::R8G8B8A8Unorm,
        TextureUsage {
            sampled: true,
            ..TextureUsage::NONE
        },
    );

    let recorder = Arc::new(CopyRecordingHost {
        inner: MockHost::new(),
        copies: Mutex::new(Vec::new()),
        writes: Mutex::new(Vec::new()),
    });
    let host: Arc<dyn HostGpu> = Arc::clone(&recorder) as Arc<dyn HostGpu>;
    let registry = DescriptorRegistry::new();

    let tex_dead = host.create_texture(&tex_desc).unwrap();
    let v_dead = host
        .create_texture_view(&TextureViewDesc::level_zero(
            tex_dead,
            Format::R8G8B8A8Unorm,
        ))
        .unwrap();
    let tex_live = host.create_texture(&tex_desc).unwrap();
    let v_live = host
        .create_texture_view(&TextureViewDesc::level_zero(
            tex_live,
            Format::R8G8B8A8Unorm,
        ))
        .unwrap();

    let src = new_test_heap_entry(&host, 4);
    let dst = new_test_heap_entry(&host, 4);
    registry.insert(Arc::clone(&src)).expect("insert src");
    registry.insert(Arc::clone(&dst)).expect("insert dst");

    src.set_slot_tracked(0, CpuDescriptorSlot::Shader(buf_desc));
    src.set_slot_tracked(1, CpuDescriptorSlot::Shader(Descriptor::Texture(v_dead)));
    src.set_slot_tracked(2, CpuDescriptorSlot::Shader(Descriptor::Texture(v_live)));

    // Retire v_dead without mutating src slots (simulating post-eviction, pre-reap state).
    let dead = HashSet::from([v_dead]);
    assert_eq!(registry.invalidate_texture_view_tokens(&dead), 0);
    assert!(recorder.writes.lock().unwrap().is_empty());

    // Copy [0..3) via Windows path (no `sync_heap_range` masking): slot 1 must be excluded from
    // `host.copy_descriptors` and overwritten with `null_desc`, while slots 0 and 2 copy intact.
    let chunk = vec![DescriptorCopyChunk {
        dst_entry: Arc::clone(&dst),
        dst_slot: 0,
        src_entry: Arc::clone(&src),
        src_slot: 0,
        count: 3,
    }];
    assert!(copy_host_descriptor_chunks(
        &*host,
        &registry,
        DeviceOrigin::Windows,
        &chunk,
        3
    ));
    let recorded_copies = std::mem::take(&mut *recorder.copies.lock().unwrap());
    assert_eq!(recorded_copies.len(), 1);
    assert_eq!(recorded_copies[0].len(), 2);
    assert_eq!(recorded_copies[0][0].src.first, 0);
    assert_eq!(recorded_copies[0][0].src.count, 1);
    assert_eq!(recorded_copies[0][1].src.first, 2);
    assert_eq!(recorded_copies[0][1].src.count, 1);
    let recorded_writes = std::mem::take(&mut *recorder.writes.lock().unwrap());
    assert_eq!(
        recorded_writes,
        vec![(dst.host_heap_id().unwrap(), 1, vec![null_desc])]
    );
    assert_eq!(
        dst.slots.read().unwrap()[0],
        CpuDescriptorSlot::Shader(buf_desc)
    );
    assert_eq!(dst.slots.read().unwrap()[1], null_slot);
    assert_eq!(
        dst.slots.read().unwrap()[2],
        CpuDescriptorSlot::Shader(Descriptor::Texture(v_live))
    );
    assert!(!dst.texture_view_slots.read().unwrap().contains_key(&v_dead));
    assert!(dst.texture_view_slots.read().unwrap().contains_key(&v_live));

    // Reap-time scrub still finds and clears `src[1]` because eviction preserved `src`'s mirror.
    assert_eq!(registry.scrub_texture_views(&*host, &dead), 1);
    assert_eq!(src.slots.read().unwrap()[1], null_slot);
    assert!(!src.texture_view_slots.read().unwrap().contains_key(&v_dead));
}

#[test]
fn a_full_scan_covers_a_placed_heap_only_when_no_other_sync_moved_under_it() {
    use crate::exports::{GuestMemoryPin, GuestMemoryPinner};
    use gantry_host_api::descriptor::{DescriptorHeapDesc, DescriptorKind, SamplerDesc};
    use gantry_host_api::mock::MockHost;

    type Hook = Arc<Mutex<Option<Box<dyn Fn() + Send>>>>;
    struct Pin(Hook);
    impl GuestMemoryPin for Pin {}
    impl Drop for Pin {
        // The pin is released between the scan's read and its write to the host.
        fn drop(&mut self) {
            if let Some(hook) = self.0.lock().unwrap().as_ref() {
                hook();
            }
        }
    }
    struct Pinner(Hook, Arc<std::sync::atomic::AtomicUsize>);
    impl GuestMemoryPinner for Pinner {
        fn pin_readable(&self, _addr: usize, size: usize) -> Option<Box<dyn GuestMemoryPin>> {
            (size <= self.1.load(std::sync::atomic::Ordering::Relaxed))
                .then(|| Box::new(Pin(Arc::clone(&self.0))) as Box<dyn GuestMemoryPin>)
        }
        fn pin_writable(&self, _addr: usize, _size: usize) -> Option<Box<dyn GuestMemoryPin>> {
            None
        }
    }

    // The most the mock host takes.
    let count = 4096u32;
    let last = count - 1;
    let (memory, _) = try_alloc_descriptor_heap_storage(count).expect("storage");
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let host_heap = host
        .create_descriptor_heap(&DescriptorHeapDesc {
            kind: DescriptorKind::Sampler,
            count,
            shader_visible: true,
        })
        .expect("host heap");
    let mut entry = placed_entry(count, memory.as_ptr() as usize);
    {
        let entry = Arc::get_mut(&mut entry).expect("unshared");
        entry.desc.ty = D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER;
        entry.host_heap = Some(Arc::new(
            crate::host_handle::OwnedDescriptorHeap::new_detached(Arc::clone(&host), host_heap),
        ));
        entry.last_synced = vec![0; count as usize].into();
    }
    let registry = DescriptorRegistry::new();
    let hook: Hook = Arc::default();
    let largest_pin = Arc::new(std::sync::atomic::AtomicUsize::new(usize::MAX));
    registry.set_memory_hooks(
        None,
        Some(Arc::new(Pinner(
            Arc::clone(&hook),
            Arc::clone(&largest_pin),
        ))),
    );
    registry.try_insert(Arc::clone(&entry)).expect("insert");
    let token = registry
        .intern_xbox_token(
            D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
            Descriptor::Sampler(SamplerDesc::default()),
            None,
        )
        .expect("token");
    let key = Arc::as_ptr(&entry) as usize;
    let mirrored = |slot: u32| entry.last_synced.get(slot as usize).unwrap() == token[1];

    // A raw write by another guest thread, then a submission.
    std::thread::scope(|scope| {
        scope.spawn(|| memory[last as usize].write_words(token));
    });
    assert!(
        registry
            .sync_all_shader_visible_heaps(&*host)
            .contains(&key)
    );
    assert!(mirrored(last));

    // Another sync commits the slot between this scan's read and its write.
    memory[10].write_words(token);
    let other = Arc::clone(&entry);
    *hook.lock().unwrap() = Some(Box::new(move || other.set_last_synced_word(10, 1)));
    assert!(
        !registry
            .sync_all_shader_visible_heaps(&*host)
            .contains(&key)
    );
    assert!(!mirrored(10));

    *hook.lock().unwrap() = None;
    assert!(
        registry
            .sync_all_shader_visible_heaps(&*host)
            .contains(&key)
    );
    assert!(mirrored(10));

    // The whole heap cannot be pinned: it was not read, so a later table sync must not skip it.
    memory[20].write_words(token);
    largest_pin.store(
        DESCRIPTOR_HANDLE_INCREMENT,
        std::sync::atomic::Ordering::Relaxed,
    );
    assert!(
        !registry
            .sync_all_shader_visible_heaps(&*host)
            .contains(&key)
    );
    assert!(!mirrored(20));
    assert!(registry.sync_heap_range(&*host, &entry, 20, 1, "table"));
    assert!(mirrored(20));
}

#[test]
fn dead_buffer_ranges_merge_split_and_query() {
    let mut map = super::registry::DeadBufferRanges::default();
    assert!(map.is_empty());
    assert!(!map.contains_address(0));
    assert!(!map.contains_address(0x1000));

    // Zero base/size are ignored.
    assert!(!map.insert_range(0, 64));
    assert!(!map.insert_range(0x1000, 0));
    assert!(map.is_empty());

    // Disjoint + adjacent + overlapping merge.
    assert!(map.insert_range(0x1000, 0x100));
    assert!(map.insert_range(0x1200, 0x100));
    assert_eq!(map.len(), 2);
    assert!(map.insert_range(0x1100, 0x100));
    assert_eq!(map.len(), 1);
    assert!(map.contains_address(0x1000));
    assert!(map.contains_address(0x12FF));
    assert!(!map.contains_address(0x0FFF));
    assert!(!map.contains_address(0x1300));

    // Splitting a live allocation out of the middle preserves head and tail.
    assert!(map.clear_live_range(0x1100, 0x100));
    assert_eq!(map.len(), 2);
    assert!(map.contains_address(0x10FF));
    assert!(!map.contains_address(0x1100));
    assert!(!map.contains_address(0x11FF));
    assert!(map.contains_address(0x1200));

    // Clearing a range covering both remaining intervals empties the map.
    assert!(map.clear_live_range(0x0F00, 0x500));
    assert!(map.is_empty());
    assert!(!map.contains_address(0x1000));
    assert!(!map.contains_address(0x1200));
}

#[test]
fn buffer_view_phase1_invalidates_without_host_write_and_phase2_scrubs_before_destroy() {
    use gantry_host_api::command::{
        Barrier, BufferCopy, BufferTextureCopy, CommandListKind, DescriptorTable, DispatchArgs,
        DrawArgs, DrawIndexedArgs, IndexBufferView, RenderPassDesc, RootConstants, RootDescriptor,
        ScissorRect, SubmitDesc, TextureCopy, VertexBufferView, Viewport,
    };
    use gantry_host_api::descriptor::{DescriptorCopy, DescriptorRange};
    use gantry_host_api::descriptor::{DescriptorHeapDesc, DescriptorKind};
    use gantry_host_api::device::{AdapterInfo, DeviceInfo, Features};
    use gantry_host_api::mock::MockHost;
    use gantry_host_api::pipeline::{ComputePipelineDesc, GraphicsPipelineDesc, RootSignatureDesc};
    use gantry_host_api::resource::{BufferDesc, BufferUsage};
    use gantry_host_api::resource::{GpuAddress, MappedRange, TextureDesc, TextureViewDesc};
    use gantry_host_api::swapchain::{AcquiredImage, PresentResult, SwapchainDesc, SwapchainInfo};
    use gantry_host_api::{
        BufferId, CommandListId, ComputePipelineId, FenceId, GpuResult, GraphicsPipelineId,
        RootSignatureId, SwapchainId,
    };
    use std::sync::atomic::AtomicU64;

    struct OrderAuditHost {
        inner: MockHost,
        events: Mutex<Vec<&'static str>>,
        writes: Mutex<Vec<(DescriptorHeapId, u32, Vec<Descriptor>)>>,
    }

    impl OrderAuditHost {
        fn new() -> Self {
            Self {
                inner: MockHost::new(),
                events: Mutex::new(Vec::new()),
                writes: Mutex::new(Vec::new()),
            }
        }
    }

    impl HostGpu for OrderAuditHost {
        fn adapter_info(&self) -> &AdapterInfo {
            self.inner.adapter_info()
        }
        fn device_info(&self) -> DeviceInfo {
            self.inner.device_info()
        }
        fn features(&self) -> &Features {
            self.inner.features()
        }
        fn create_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
            self.inner.create_buffer(desc)
        }
        fn destroy_buffer(&self, buffer: BufferId) {
            self.events.lock().unwrap().push("destroy_buffer");
            self.inner.destroy_buffer(buffer);
        }
        fn buffer_desc(&self, buffer: BufferId) -> GpuResult<BufferDesc> {
            self.inner.buffer_desc(buffer)
        }
        fn buffer_address(&self, buffer: BufferId) -> GpuResult<GpuAddress> {
            self.inner.buffer_address(buffer)
        }
        fn map_buffer(
            &self,
            buffer: BufferId,
            offset: u64,
            size: u64,
        ) -> GpuResult<MappedRange<'_>> {
            self.inner.map_buffer(buffer, offset, size)
        }
        fn unmap_buffer(&self, range: MappedRange<'_>) {
            self.inner.unmap_buffer(range);
        }
        fn create_texture(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
            self.inner.create_texture(desc)
        }
        fn destroy_texture(&self, texture: TextureId) {
            self.inner.destroy_texture(texture);
        }
        fn texture_desc(&self, texture: TextureId) -> GpuResult<TextureDesc> {
            self.inner.texture_desc(texture)
        }
        fn create_texture_view(&self, desc: &TextureViewDesc) -> GpuResult<TextureViewId> {
            self.inner.create_texture_view(desc)
        }
        fn destroy_texture_view(&self, view: TextureViewId) {
            self.inner.destroy_texture_view(view);
        }
        fn create_descriptor_heap(&self, desc: &DescriptorHeapDesc) -> GpuResult<DescriptorHeapId> {
            self.inner.create_descriptor_heap(desc)
        }
        fn destroy_descriptor_heap(&self, heap: DescriptorHeapId) {
            self.inner.destroy_descriptor_heap(heap);
        }
        fn write_descriptors(
            &self,
            heap: DescriptorHeapId,
            first_slot: u32,
            descriptors: &[Descriptor],
        ) -> GpuResult<()> {
            self.events.lock().unwrap().push("write_descriptors");
            self.writes
                .lock()
                .unwrap()
                .push((heap, first_slot, descriptors.to_vec()));
            self.inner.write_descriptors(heap, first_slot, descriptors)
        }
        fn descriptors_written(&self, range: DescriptorRange) {
            self.inner.descriptors_written(range);
        }
        fn copy_descriptors(&self, copies: &[DescriptorCopy]) -> GpuResult<()> {
            self.inner.copy_descriptors(copies)
        }
        fn create_root_signature(
            &self,
            desc: &RootSignatureDesc<'_>,
        ) -> GpuResult<RootSignatureId> {
            self.inner.create_root_signature(desc)
        }
        fn destroy_root_signature(&self, signature: RootSignatureId) {
            self.inner.destroy_root_signature(signature);
        }
        fn create_graphics_pipeline(
            &self,
            desc: &GraphicsPipelineDesc<'_>,
        ) -> GpuResult<GraphicsPipelineId> {
            self.inner.create_graphics_pipeline(desc)
        }
        fn destroy_graphics_pipeline(&self, pipeline: GraphicsPipelineId) {
            self.inner.destroy_graphics_pipeline(pipeline);
        }
        fn create_compute_pipeline(
            &self,
            desc: &ComputePipelineDesc<'_>,
        ) -> GpuResult<ComputePipelineId> {
            self.inner.create_compute_pipeline(desc)
        }
        fn destroy_compute_pipeline(&self, pipeline: ComputePipelineId) {
            self.inner.destroy_compute_pipeline(pipeline);
        }
        fn create_command_list(&self, kind: CommandListKind) -> GpuResult<CommandListId> {
            self.inner.create_command_list(kind)
        }
        fn destroy_command_list(&self, list: CommandListId) {
            self.inner.destroy_command_list(list);
        }
        fn begin_command_list(&self, list: CommandListId) -> GpuResult<()> {
            self.inner.begin_command_list(list)
        }
        fn end_command_list(&self, list: CommandListId) -> GpuResult<()> {
            self.inner.end_command_list(list)
        }
        fn reset_command_list(&self, list: CommandListId) -> GpuResult<()> {
            self.inner.reset_command_list(list)
        }
        fn barriers(&self, list: CommandListId, barriers: &[Barrier]) -> GpuResult<()> {
            self.inner.barriers(list, barriers)
        }
        fn copy_buffer(&self, list: CommandListId, copy: &BufferCopy) -> GpuResult<()> {
            self.inner.copy_buffer(list, copy)
        }
        fn copy_texture(&self, list: CommandListId, copy: &TextureCopy) -> GpuResult<()> {
            self.inner.copy_texture(list, copy)
        }
        fn copy_buffer_to_texture(
            &self,
            list: CommandListId,
            copy: &BufferTextureCopy,
        ) -> GpuResult<()> {
            self.inner.copy_buffer_to_texture(list, copy)
        }
        fn copy_texture_to_buffer(
            &self,
            list: CommandListId,
            copy: &BufferTextureCopy,
        ) -> GpuResult<()> {
            self.inner.copy_texture_to_buffer(list, copy)
        }
        fn clear_render_target(
            &self,
            list: CommandListId,
            view: TextureViewId,
            color: [f32; 4],
        ) -> GpuResult<()> {
            self.inner.clear_render_target(list, view, color)
        }
        fn clear_depth_stencil(
            &self,
            list: CommandListId,
            view: TextureViewId,
            depth: f32,
            stencil: u8,
        ) -> GpuResult<()> {
            self.inner.clear_depth_stencil(list, view, depth, stencil)
        }
        fn begin_render_pass(
            &self,
            list: CommandListId,
            desc: &RenderPassDesc<'_>,
        ) -> GpuResult<()> {
            self.inner.begin_render_pass(list, desc)
        }
        fn end_render_pass(&self, list: CommandListId) -> GpuResult<()> {
            self.inner.end_render_pass(list)
        }
        fn set_viewports(&self, list: CommandListId, viewports: &[Viewport]) -> GpuResult<()> {
            self.inner.set_viewports(list, viewports)
        }
        fn set_scissors(&self, list: CommandListId, scissors: &[ScissorRect]) -> GpuResult<()> {
            self.inner.set_scissors(list, scissors)
        }
        fn bind_graphics_pipeline(
            &self,
            list: CommandListId,
            pipeline: GraphicsPipelineId,
        ) -> GpuResult<()> {
            self.inner.bind_graphics_pipeline(list, pipeline)
        }
        fn bind_compute_pipeline(
            &self,
            list: CommandListId,
            pipeline: ComputePipelineId,
        ) -> GpuResult<()> {
            self.inner.bind_compute_pipeline(list, pipeline)
        }
        fn set_root_constants(&self, list: CommandListId, rc: RootConstants<'_>) -> GpuResult<()> {
            self.inner.set_root_constants(list, rc)
        }
        fn set_root_descriptor(&self, list: CommandListId, rd: RootDescriptor) -> GpuResult<()> {
            self.inner.set_root_descriptor(list, rd)
        }
        fn set_descriptor_table(
            &self,
            list: CommandListId,
            table: DescriptorTable<'_>,
        ) -> GpuResult<()> {
            self.inner.set_descriptor_table(list, table)
        }
        fn set_vertex_buffers(
            &self,
            list: CommandListId,
            first: u32,
            views: &[VertexBufferView],
        ) -> GpuResult<()> {
            self.inner.set_vertex_buffers(list, first, views)
        }
        fn set_index_buffer(&self, list: CommandListId, view: IndexBufferView) -> GpuResult<()> {
            self.inner.set_index_buffer(list, view)
        }
        fn draw(&self, list: CommandListId, args: DrawArgs) -> GpuResult<()> {
            self.inner.draw(list, args)
        }
        fn draw_indexed(&self, list: CommandListId, args: DrawIndexedArgs) -> GpuResult<()> {
            self.inner.draw_indexed(list, args)
        }
        fn dispatch(&self, list: CommandListId, args: DispatchArgs) -> GpuResult<()> {
            self.inner.dispatch(list, args)
        }
        fn create_fence(&self, initial_value: u64) -> GpuResult<FenceId> {
            self.inner.create_fence(initial_value)
        }
        fn destroy_fence(&self, fence: FenceId) {
            self.inner.destroy_fence(fence);
        }
        fn fence_value(&self, fence: FenceId) -> GpuResult<u64> {
            self.inner.fence_value(fence)
        }
        fn wait_fence(&self, fence: FenceId, value: u64, timeout_ns: Option<u64>) -> GpuResult<()> {
            self.inner.wait_fence(fence, value, timeout_ns)
        }
        fn submit(&self, desc: &SubmitDesc<'_>) -> GpuResult<()> {
            self.inner.submit(desc)
        }
        fn wait_idle(&self) -> GpuResult<()> {
            self.inner.wait_idle()
        }
        fn create_swapchain(&self, desc: &SwapchainDesc) -> GpuResult<SwapchainId> {
            self.inner.create_swapchain(desc)
        }
        fn destroy_swapchain(&self, swapchain: SwapchainId) {
            self.inner.destroy_swapchain(swapchain);
        }
        fn swapchain_info(&self, swapchain: SwapchainId) -> GpuResult<SwapchainInfo> {
            self.inner.swapchain_info(swapchain)
        }
        fn acquire_next_image(
            &self,
            swapchain: SwapchainId,
            timeout_ns: Option<u64>,
        ) -> GpuResult<AcquiredImage> {
            self.inner.acquire_next_image(swapchain, timeout_ns)
        }
        fn present(
            &self,
            swapchain: SwapchainId,
            image: AcquiredImage,
        ) -> GpuResult<PresentResult> {
            self.inner.present(swapchain, image)
        }
        fn resize_swapchain(
            &self,
            swapchain: SwapchainId,
            width: u32,
            height: u32,
        ) -> GpuResult<SwapchainInfo> {
            self.inner.resize_swapchain(swapchain, width, height)
        }
    }

    let audit = Arc::new(OrderAuditHost::new());
    let host: Arc<dyn HostGpu> = Arc::clone(&audit) as Arc<dyn HostGpu>;
    let registry = Arc::new(DescriptorRegistry::new());
    let timeline = Arc::new(crate::resource::DeviceTimeline::new());
    let reaper = crate::resource::DeferredBufferReaper::with_descriptors_and_timeline(
        Arc::downgrade(&registry),
        Arc::clone(&timeline),
    );
    reaper.set_live_reclaim_watermarks(0, 0);

    let buf_usage = BufferUsage {
        shader_read: true,
        unordered_access: true,
        constant: true,
        ..BufferUsage::NONE
    };
    let victim = host
        .create_buffer(&BufferDesc::new(512, buf_usage))
        .expect("victim");
    let survivor = host
        .create_buffer(&BufferDesc::new(256, buf_usage))
        .expect("survivor");
    let victim_bda = host.buffer_address(victim).expect("victim bda");
    let survivor_bda = host.buffer_address(survivor).expect("survivor bda");

    // Live heap (4 slots):
    // - slot 0: inline-token view at victim_bda
    // - slot 1: table-token view (meta mismatch forces token table row) at victim_bda + 128
    // - slot 2: RTAS view stored as Descriptor::Buffer(raw(victim_bda + 256, 0))
    // - slot 3: live survivor view
    let heap = new_test_heap_entry(&host, 4);
    let mut tracked_last_synced = crate::heap::SyncedWords::try_new(4).unwrap();
    let heap_with_sync = Arc::new(HeapEntry {
        order: crate::heap::SlotOrder::default(),
        desc: heap.desc,
        host_heap: heap.host_heap.clone(),
        slots: RwLock::new(vec![CpuDescriptorSlot::Empty; 4]),
        texture_view_slots: Default::default(),
        buffer_bda_slots: Default::default(),
        uav_subresources: Default::default(),
        buffer_view_meta: Default::default(),
        last_reconciled_shadow_gen: AtomicU64::new(0),
        last_synced: std::mem::take(&mut tracked_last_synced),
        cpu_backing: HeapCpuBacking::Owned(OwnedHeapBacking::Heap(
            try_alloc_descriptor_heap_storage(4).unwrap().0,
        )),
        com_ptr: AtomicUsize::new(0),
        tracking: Default::default(),
    });
    let detached = new_test_heap_entry(&host, 2);
    let _live_id = registry.insert(Arc::clone(&heap_with_sync)).unwrap();
    let detached_id = registry.insert(Arc::clone(&detached)).unwrap();
    registry.remove(detached_id);

    let inline_view = BufferView::raw(victim_bda, 64);
    let table_view = BufferView::raw(victim_bda + 128, 64);
    let table_meta = BufferViewMeta {
        slab_id: Some(victim),
        slab_offset: 128,
        size: 64,
        stride: 0,
        format: None,
        is_uav: false,
        is_rtas: false,
        guest_va: 0, // forces token-table row instead of inline view token
        guest_host_bda: victim_bda + 128,
        currently_shadow: false,
    };
    let rtas_view = BufferView::raw(victim_bda + 256, 0);
    let survivor_view = BufferView::raw(survivor_bda, 64);

    let inline_tok = registry
        .intern_xbox_token_with_meta(
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            Descriptor::Buffer(inline_view),
            None,
            None,
        )
        .expect("inline token");
    let table_tok = registry
        .intern_xbox_token_with_meta(
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            Descriptor::Buffer(table_view),
            None,
            Some(table_meta),
        )
        .expect("table token");
    let (table_tok_id, table_tok_gen, _) =
        super::encoding::decode_xbox_desc_token(table_tok).expect("table token decode");

    heap_with_sync.set_slot_tracked(
        0,
        CpuDescriptorSlot::Shader(Descriptor::Buffer(inline_view)),
    );
    heap_with_sync.set_slot_tracked(1, CpuDescriptorSlot::Shader(Descriptor::Buffer(table_view)));
    heap_with_sync.set_slot_tracked(2, CpuDescriptorSlot::Shader(Descriptor::Buffer(rtas_view)));
    heap_with_sync.set_slot_tracked(
        3,
        CpuDescriptorSlot::Shader(Descriptor::Buffer(survivor_view)),
    );
    assert!(registry.write_xbox_slot_token(&heap_with_sync, 0, inline_tok));
    assert!(registry.write_xbox_slot_token(&heap_with_sync, 1, table_tok));
    heap_with_sync.set_last_synced_word(2, 0x1234);
    heap_with_sync.set_last_synced_word(3, 0x5678);
    detached.set_slot_tracked(
        0,
        CpuDescriptorSlot::Shader(Descriptor::Buffer(inline_view)),
    );

    // Pin an active recording epoch so retiring `victim` performs Phase 1 only and defers Phase 2.
    let epoch = timeline.pin_recording_epoch();
    audit.events.lock().unwrap().clear();
    audit.writes.lock().unwrap().clear();

    reaper.retire_buffer(&*host, victim, 512);
    assert_eq!(reaper.pending_count(), 1);
    assert!(
        audit.events.lock().unwrap().is_empty(),
        "Phase 1 must not write host heap or destroy buffer"
    );
    assert!(registry.is_buffer_bda_dead(victim_bda));
    assert!(registry.is_buffer_bda_dead(victim_bda + 256));
    assert!(!registry.is_buffer_bda_dead(survivor_bda));
    assert!(!registry.is_token_live(
        table_tok_id,
        table_tok_gen,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
    ));
    assert_eq!(
        heap_with_sync.last_synced.get(0),
        Some(super::registry::RETIRED_LAST_SYNCED_SENTINEL)
    );
    assert_eq!(
        heap_with_sync.last_synced.get(1),
        Some(super::registry::RETIRED_LAST_SYNCED_SENTINEL)
    );
    // Size-0 RTAS guest-VA view whose numerical address falls inside `victim`'s dead host BDA
    // range must NOT be poisoned or scrubbed.
    assert_eq!(heap_with_sync.last_synced.get(2), Some(0x1234));
    assert_eq!(heap_with_sync.last_synced.get(3), Some(0x5678));

    // Phase 2: release epoch and reap -> must scrub both live and detached heaps strictly before
    // `host.destroy_buffer(victim)`.
    timeline.release_recording_epoch(epoch);
    assert_eq!(reaper.reap_completed(&*host), 1);
    let events = audit.events.lock().unwrap().clone();
    let first_write = events
        .iter()
        .position(|&e| e == "write_descriptors")
        .expect("scrub writes");
    let destroy_pos = events
        .iter()
        .position(|&e| e == "destroy_buffer")
        .expect("destroy");
    assert!(
        first_write < destroy_pos,
        "scrub must run strictly before destroy_buffer: {events:?}"
    );

    let null_desc = Descriptor::Buffer(BufferView::raw(0, 0));
    let null_slot = CpuDescriptorSlot::Shader(null_desc);
    {
        let slots = heap_with_sync.slots.read().unwrap();
        assert_eq!(slots[0], null_slot);
        assert_eq!(slots[1], null_slot);
        assert_eq!(
            slots[2],
            CpuDescriptorSlot::Shader(Descriptor::Buffer(rtas_view))
        );
        assert_eq!(
            slots[3],
            CpuDescriptorSlot::Shader(Descriptor::Buffer(survivor_view))
        );
    }
    assert_eq!(detached.slots.read().unwrap()[0], null_slot);
    {
        let index = heap_with_sync.buffer_bda_slots.read().unwrap();
        assert_eq!(index.bucket_count(), 1);
        assert_eq!(index.bucket_slots(survivor_bda), Some(vec![3]));
        assert!(!index.contains_slot(victim_bda, 0));
        assert!(!index.contains_slot(victim_bda + 128, 1));
    }
    assert!(detached.buffer_bda_slots.read().unwrap().is_empty());

    // Recycled BDA clears the dead interval so a new live buffer view at the exact same address
    // can be interned and synced again.
    let dead_start = victim_bda;
    registry.note_live_buffer_range(dead_start, 512);
    assert!(!registry.is_buffer_bda_dead(dead_start));
    assert!(
        registry
            .intern_xbox_token_with_meta(
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                Descriptor::Buffer(BufferView::raw(dead_start, 64)),
                None,
                None,
            )
            .is_some()
    );
    let _ = DescriptorHeapDesc::new(DescriptorKind::ShaderResourceView, 1);
}

#[test]
fn copy_descriptors_and_placed_sync_mask_dead_buffer_views() {
    use crate::device::DeviceOrigin;
    use crate::device::descriptors::{DescriptorCopyChunk, copy_host_descriptor_chunks};
    use crate::exports::{GuestMemoryPin, GuestMemoryPinner};
    use gantry_host_api::mock::MockHost;

    struct DummyPin;
    impl GuestMemoryPin for DummyPin {}
    struct DummyPinner;
    impl GuestMemoryPinner for DummyPinner {
        fn pin_readable(&self, _addr: usize, _len: usize) -> Option<Box<dyn GuestMemoryPin>> {
            Some(Box::new(DummyPin))
        }
        fn pin_writable(&self, _addr: usize, _len: usize) -> Option<Box<dyn GuestMemoryPin>> {
            Some(Box::new(DummyPin))
        }
    }

    let null_desc = Descriptor::Buffer(BufferView::raw(0, 0));
    let null_slot = CpuDescriptorSlot::Shader(null_desc);
    let dead_bda = 0x4400_0000u64;
    let live_bda = 0x4500_0000u64;
    let dead_desc = Descriptor::Buffer(BufferView::raw(dead_bda, 64));
    let live_desc = Descriptor::Buffer(BufferView::raw(live_bda, 64));

    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let registry = DescriptorRegistry::new();
    let src = new_test_heap_entry(&host, 2);
    let dst = new_test_heap_entry(&host, 2);
    registry.insert(Arc::clone(&src)).unwrap();
    registry.insert(Arc::clone(&dst)).unwrap();

    src.set_slot_tracked(0, CpuDescriptorSlot::Shader(dead_desc));
    src.set_slot_tracked(1, CpuDescriptorSlot::Shader(live_desc));
    assert_eq!(registry.invalidate_buffer_views(&[(dead_bda, 128)]), 0);

    // CopyDescriptors must replace the dead buffer slot with null while copying the live slot.
    let chunk = vec![DescriptorCopyChunk {
        dst_entry: Arc::clone(&dst),
        dst_slot: 0,
        src_entry: Arc::clone(&src),
        src_slot: 0,
        count: 2,
    }];
    assert!(copy_host_descriptor_chunks(
        &*host,
        &registry,
        DeviceOrigin::Windows,
        &chunk,
        2,
    ));
    assert_eq!(dst.slots.read().unwrap()[0], null_slot);
    assert_eq!(
        dst.slots.read().unwrap()[1],
        CpuDescriptorSlot::Shader(live_desc)
    );
    {
        let index = dst.buffer_bda_slots.read().unwrap();
        assert_eq!(index.bucket_count(), 1);
        assert_eq!(index.bucket_slots(live_bda), Some(vec![1]));
        assert!(!index.contains_bucket(dead_bda));
    }

    // Stale inline token sitting in a placed heap's guest memory must sync to null, never
    // resurrecting the dead BDA.
    let (storage, _) = try_alloc_descriptor_heap_storage(2).unwrap();
    let guest_base = storage.as_ptr() as usize;
    let guest_bytes = storage.len() * DESCRIPTOR_HANDLE_INCREMENT;
    let placed = Arc::new(HeapEntry {
        order: crate::heap::SlotOrder::default(),
        desc: D3D12_DESCRIPTOR_HEAP_DESC {
            ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            num_descriptors: 2,
            flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            node_mask: 0,
        },
        host_heap: dst.host_heap.clone(),
        slots: RwLock::new(vec![
            CpuDescriptorSlot::Shader(dead_desc),
            CpuDescriptorSlot::Empty,
        ]),
        texture_view_slots: Default::default(),
        buffer_bda_slots: Default::default(),
        uav_subresources: Default::default(),
        buffer_view_meta: Default::default(),
        last_reconciled_shadow_gen: AtomicU64::new(0),
        last_synced: crate::heap::SyncedWords::try_new(2).unwrap(),
        cpu_backing: HeapCpuBacking::Placed(crate::placement::PlacementBacking {
            address: guest_base,
            byte_len: guest_bytes,
        }),
        com_ptr: AtomicUsize::new(0),
        tracking: Default::default(),
    });
    registry.set_memory_hooks(None, Some(Arc::new(DummyPinner)));
    let dead_tok = super::view_token::encode(
        registry.view_generation,
        0,
        &BufferView::raw(dead_bda, 64),
        None,
    )
    .expect("inline token");
    let live_tok = registry
        .intern_xbox_token_with_meta(
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            live_desc,
            None,
            None,
        )
        .expect("live token");
    storage[0].write_words(dead_tok);
    storage[1].write_words(live_tok);
    assert!(registry.sync_heap_range(&*host, &placed, 0, 2, "test"));
    assert_eq!(placed.slots.read().unwrap()[0], null_slot);
    assert_eq!(
        placed.slots.read().unwrap()[1],
        CpuDescriptorSlot::Shader(live_desc)
    );
    assert!(
        placed
            .buffer_bda_slots
            .read()
            .unwrap()
            .contains_slot(live_bda, 1)
    );
    assert!(
        !placed
            .buffer_bda_slots
            .read()
            .unwrap()
            .contains_bucket(dead_bda)
    );
}

#[test]
fn submit_sync_epoch_guard_protects_buffer_until_ticket_completes() {
    use gantry_host_api::mock::MockHost;
    use gantry_host_api::resource::BufferDesc;

    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let registry = Arc::new(DescriptorRegistry::new());
    let timeline = Arc::new(crate::resource::DeviceTimeline::new());
    let reaper = crate::resource::DeferredBufferReaper::with_descriptors_and_timeline(
        Arc::downgrade(&registry),
        Arc::clone(&timeline),
    );
    let fence = host.create_fence(0).expect("fence");
    let queue = Arc::new(crate::queue::ScratchBufferReaper::new(
        Arc::clone(&host),
        fence,
    ));
    timeline.register_queue(&queue);

    let buf = host
        .create_buffer(&BufferDesc::new(
            256,
            gantry_host_api::resource::BufferUsage {
                shader_read: true,
                ..gantry_host_api::resource::BufferUsage::NONE
            },
        ))
        .expect("buf");
    let sync_guard = crate::cmdlist::ReplayEpochPinGuard::pin(Some(Arc::clone(&timeline)));
    assert!(sync_guard.is_pinned());

    reaper.retire_buffer(&*host, buf, 256);
    assert_eq!(reaper.pending_count(), 1);
    assert_eq!(reaper.reap_completed(&*host), 0);
    assert!(host.buffer_desc(buf).is_ok());

    queue.record_submitted(1);
    sync_guard.transition_to_submitted(&queue, 1);
    assert_eq!(reaper.reap_completed(&*host), 0);
    assert!(host.buffer_desc(buf).is_ok());

    host.signal_fence(fence, 1).expect("signal");
    assert_eq!(reaper.reap_completed(&*host), 1);
    assert!(host.buffer_desc(buf).is_err());
}

#[test]
fn has_retired_texture_views_tracks_insert_partial_clear_and_full_clear() {
    let registry = DescriptorRegistry::new();
    let v1 = TextureViewId::new(101, 1);
    let v2 = TextureViewId::new(102, 1);

    assert!(!registry.has_retired_texture_views());
    assert!(!registry.is_texture_view_retired(v1));
    assert_eq!(registry.retired_texture_view_count(), 0);

    // Clearing while empty is a no-op.
    registry.clear_retired_texture_views([v1]);
    assert!(!registry.has_retired_texture_views());

    // Empty invalidation does not flip the flag.
    let empty: HashSet<TextureViewId> = HashSet::new();
    assert_eq!(registry.invalidate_texture_view_tokens(&empty), 0);
    assert!(!registry.has_retired_texture_views());

    // Retiring two views sets the flag to true.
    let dead: HashSet<TextureViewId> = [v1, v2].into_iter().collect();
    let _ = registry.invalidate_texture_view_tokens(&dead);
    assert!(registry.has_retired_texture_views());
    assert!(registry.is_texture_view_retired(v1));
    assert!(registry.is_texture_view_retired(v2));
    assert_eq!(registry.retired_texture_view_count(), 2);

    // Clearing one view leaves the flag true.
    registry.clear_retired_texture_views([v1]);
    assert!(registry.has_retired_texture_views());
    assert!(!registry.is_texture_view_retired(v1));
    assert!(registry.is_texture_view_retired(v2));
    assert_eq!(registry.retired_texture_view_count(), 1);

    // Clearing the last view resets the flag to false.
    registry.clear_retired_texture_views([v2]);
    assert!(!registry.has_retired_texture_views());
    assert!(!registry.is_texture_view_retired(v2));
    assert_eq!(registry.retired_texture_view_count(), 0);
}

#[test]
fn sync_copy_source_single_and_token_validation_and_side_table_guards() {
    use gantry_host_api::mock::MockHost;
    use gantry_host_api::resource::{
        BufferDesc, BufferUsage, TextureDesc, TextureUsage, TextureViewDesc,
    };

    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let reg = DescriptorRegistry::new();
    let other_reg = DescriptorRegistry::new();
    let entry = test_entry(4);
    let host_heap = host
        .create_descriptor_heap(&gantry_host_api::descriptor::DescriptorHeapDesc {
            kind: gantry_host_api::descriptor::DescriptorKind::ShaderResourceView,
            count: 4,
            shader_visible: true,
        })
        .expect("host heap");
    let tracked = Arc::new(HeapEntry {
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
        slots: RwLock::new(vec![CpuDescriptorSlot::Empty; 4]),
        texture_view_slots: Default::default(),
        buffer_bda_slots: Default::default(),
        uav_subresources: Default::default(),
        buffer_view_meta: Default::default(),
        last_reconciled_shadow_gen: AtomicU64::new(0),
        last_synced: vec![0u64; 4].into(),
        cpu_backing: HeapCpuBacking::Owned(OwnedHeapBacking::Heap(
            try_alloc_descriptor_heap_storage(4).expect("storage").0,
        )),
        com_ptr: AtomicUsize::new(0),
        tracking: Default::default(),
    });
    reg.try_insert(Arc::clone(&tracked)).expect("insert");

    // Empty side-table clears remain empty without inserting anything.
    entry.set_uav_subresource(0, None);
    entry.set_buffer_view_meta(0, None);
    assert!(!entry.has_uav_subresources());
    assert!(!entry.has_buffer_view_meta());

    let tex = host
        .create_texture(&TextureDesc::texture_2d(
            4,
            4,
            Format::R8G8B8A8Unorm,
            TextureUsage {
                sampled: true,
                unordered_access: true,
                ..TextureUsage::NONE
            },
        ))
        .expect("tex");
    let view = host
        .create_texture_view(&TextureViewDesc::level_zero(tex, Format::R8G8B8A8Unorm))
        .expect("view");
    let buf = host
        .create_buffer(&BufferDesc::new(256, BufferUsage::CONSTANT))
        .expect("buf");
    let bda = host.buffer_address(buf).expect("bda");
    let uav_sub = UavTextureSubresource {
        base_mip: 0,
        base_layer: 1,
        layer_count: 1,
    };
    let buf_meta = BufferViewMeta {
        slab_id: Some(buf),
        slab_offset: 0,
        size: 64,
        stride: 0,
        format: None,
        is_uav: false,
        is_rtas: false,
        guest_va: 0x3000_0000,
        guest_host_bda: bda,
        currently_shadow: false,
    };

    // Pre-extracted ID tracking helpers.
    {
        let _slots = entry.slots.write().unwrap();
        entry.track_texture_view_id_change(0, None, None);
        assert!(entry.texture_view_slots.read().unwrap().is_empty());
        entry.track_texture_view_id_change(0, None, Some(view));
        assert!(
            entry
                .texture_view_slots
                .read()
                .unwrap()
                .get(&view)
                .is_some()
        );
        entry.track_texture_view_id_change(0, Some(view), Some(view));
        assert!(
            entry
                .texture_view_slots
                .read()
                .unwrap()
                .get(&view)
                .is_some()
        );
        entry.track_texture_view_id_change(0, Some(view), None);
        assert!(entry.texture_view_slots.read().unwrap().is_empty());

        entry.track_buffer_bda_value_change(1, None, None);
        assert!(entry.buffer_bda_slots.read().unwrap().is_empty());
        entry.track_buffer_bda_value_change(1, None, Some(bda));
        assert!(!entry.buffer_bda_slots.read().unwrap().is_empty());
        entry.track_buffer_bda_value_change(1, Some(bda), Some(bda));
        assert!(!entry.buffer_bda_slots.read().unwrap().is_empty());
        entry.track_buffer_bda_value_change(1, Some(bda), None);
        assert!(entry.buffer_bda_slots.read().unwrap().is_empty());
    }

    // Table token validation and load_words round-trip.
    let tex_desc = Descriptor::StorageTexture(view);
    let tok_tex = reg
        .intern_xbox_token(
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            tex_desc,
            Some(uav_sub),
        )
        .expect("tok tex");
    let tok_other_gen = other_reg
        .intern_xbox_token(
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            tex_desc,
            Some(uav_sub),
        )
        .expect("tok other gen");
    assert!(reg.validate_xbox_token_matches(
        tok_tex,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        tex_desc,
        Some(uav_sub),
        None,
    ));
    assert!(!reg.validate_xbox_token_matches(
        tok_tex,
        D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
        tex_desc,
        Some(uav_sub),
        None,
    ));
    assert!(!reg.validate_xbox_token_matches(
        tok_tex,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        tex_desc,
        None,
        None,
    ));
    assert!(!reg.validate_xbox_token_matches(
        tok_other_gen,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        tex_desc,
        Some(uav_sub),
        None,
    ));
    let mut corrupt = tok_tex;
    corrupt[2] ^= 1;
    assert!(!reg.validate_xbox_token_matches(
        corrupt,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        tex_desc,
        Some(uav_sub),
        None,
    ));

    // Inline buffer view token validation.
    let buf_desc = Descriptor::Buffer(BufferView::raw(bda, 64));
    let tok_buf = reg
        .intern_xbox_token_with_meta(
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            buf_desc,
            None,
            Some(buf_meta),
        )
        .expect("tok buf");
    assert!(reg.validate_xbox_token_matches(
        tok_buf,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        buf_desc,
        None,
        Some(buf_meta),
    ));
    let mut zero_va_meta = buf_meta;
    zero_va_meta.guest_va = 0;
    assert!(!reg.validate_xbox_token_matches(
        tok_buf,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        buf_desc,
        None,
        Some(zero_va_meta),
    ));

    // `sync_copy_source_single`: returns words when unchanged, `None` when changed/cleared.
    assert!(reg.write_xbox_slot_token(&tracked, 0, tok_tex));
    if let HeapCpuBacking::Owned(ref backing) = tracked.cpu_backing {
        assert_eq!(backing.get(0).unwrap().load_words(), tok_tex);
    }
    assert_eq!(
        reg.sync_copy_source_single(&*host, &tracked, 0),
        (true, Some(tok_tex))
    );
    if let HeapCpuBacking::Owned(ref backing) = tracked.cpu_backing {
        backing.get(0).unwrap().write_words(tok_buf);
    }
    assert_eq!(
        reg.sync_copy_source_single(&*host, &tracked, 0),
        (true, None)
    );
    assert_eq!(
        reg.sync_copy_source_single(&*host, &tracked, 0),
        (true, Some(tok_buf))
    );
}

#[test]
fn sync_runs_scratch_reuses_buffers_handles_reentrancy_panics_and_caps_capacity() {
    use super::registry::{
        ClearedTokenCandidate, MAX_RETAINED_SYNC_SCRATCH, ResolvedMirrorEntry, SyncRunsScratchGuard,
    };

    // Isolate thread-local state on a fresh thread so parallel tests cannot interfere.
    std::thread::spawn(|| {
        let null = Descriptor::Buffer(BufferView::raw(0, 0));
        let (changed_ptr, cleared_ptr, resolved_ptr, changed_cap, cleared_cap, resolved_cap);
        {
            let mut guard = SyncRunsScratchGuard::acquire();
            let s = guard.get_mut();
            s.found.changed.reserve_exact(128);
            s.found.cleared.reserve_exact(128);
            s.resolved.reserve_exact(128);
            s.found.cleared.push(ClearedTokenCandidate {
                slot: 1,
                prev_w1: 2,
                judged_w1: 3,
            });
            s.found.changed_blocks = 7;
            s.resolved.push(ResolvedMirrorEntry {
                slot: 1,
                prev_w1: 0,
                packed_w1: 9,
                desc: null,
                uav_subresource: None,
                buffer_view_meta: None,
            });
            changed_ptr = s.found.changed.as_ptr();
            cleared_ptr = s.found.cleared.as_ptr();
            resolved_ptr = s.resolved.as_ptr();
            changed_cap = s.found.changed.capacity();
            cleared_cap = s.found.cleared.capacity();
            resolved_cap = s.resolved.capacity();
        }

        // Subsequent acquire reuses the exact same backing allocations, cleared.
        {
            let mut outer = SyncRunsScratchGuard::acquire();
            let s = outer.get_mut();
            assert!(s.found.changed.is_empty());
            assert!(s.found.cleared.is_empty());
            assert_eq!(s.found.changed_blocks, 0);
            assert!(s.resolved.is_empty());
            assert_eq!(s.found.changed.as_ptr(), changed_ptr);
            assert_eq!(s.found.cleared.as_ptr(), cleared_ptr);
            assert_eq!(s.resolved.as_ptr(), resolved_ptr);
            assert_eq!(s.found.changed.capacity(), changed_cap);
            assert_eq!(s.found.cleared.capacity(), cleared_cap);
            assert_eq!(s.resolved.capacity(), resolved_cap);

            // Re-entrant acquire succeeds without panicking and returns a distinct buffer.
            let mut inner = SyncRunsScratchGuard::acquire();
            inner.get_mut().resolved.reserve_exact(32);
            assert_ne!(inner.get_mut().resolved.as_ptr(), resolved_ptr);
        }

        // Panic while holding oversized scratch must clear, trim to cap, and restore safely.
        let panicked = std::panic::catch_unwind(|| {
            let mut guard = SyncRunsScratchGuard::acquire();
            let s = guard.get_mut();
            s.found.changed.reserve(MAX_RETAINED_SYNC_SCRATCH + 4096);
            s.found.cleared.reserve(MAX_RETAINED_SYNC_SCRATCH + 4096);
            s.resolved.reserve(MAX_RETAINED_SYNC_SCRATCH + 4096);
            s.found.changed_blocks = 42;
            panic!("synthetic unwind");
        });
        assert!(panicked.is_err());

        let mut after = SyncRunsScratchGuard::acquire();
        let s = after.get_mut();
        assert!(s.found.changed.is_empty());
        assert!(s.found.cleared.is_empty());
        assert_eq!(s.found.changed_blocks, 0);
        assert!(s.resolved.is_empty());
        assert!(s.found.changed.capacity() <= MAX_RETAINED_SYNC_SCRATCH);
        assert!(s.found.cleared.capacity() <= MAX_RETAINED_SYNC_SCRATCH);
        assert!(s.resolved.capacity() <= MAX_RETAINED_SYNC_SCRATCH);
    })
    .join()
    .expect("scratch test thread");
}

#[test]
fn sync_heap_runs_reuses_scratch_across_repeated_submits_and_clear_only_syncs() {
    use gantry_host_api::mock::MockHost;
    use gantry_host_api::resource::{
        BufferDesc, BufferUsage, TextureDesc, TextureUsage, TextureViewDesc,
    };

    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let host_heap = host
        .create_descriptor_heap(&gantry_host_api::descriptor::DescriptorHeapDesc {
            kind: gantry_host_api::descriptor::DescriptorKind::ShaderResourceView,
            count: 32,
            shader_visible: true,
        })
        .expect("host heap");
    let (storage, slots) = try_alloc_descriptor_heap_storage(32).expect("storage");
    let entry = Arc::new(HeapEntry {
        order: crate::heap::SlotOrder::default(),
        desc: D3D12_DESCRIPTOR_HEAP_DESC {
            ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            num_descriptors: 32,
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
        last_synced: vec![0u64; 32].into(),
        cpu_backing: HeapCpuBacking::Owned(OwnedHeapBacking::Heap(storage)),
        com_ptr: AtomicUsize::new(0),
        tracking: Default::default(),
    });
    let reg = DescriptorRegistry::new();
    let tex = host
        .create_texture(&TextureDesc::texture_2d(
            4,
            4,
            Format::R8G8B8A8Unorm,
            TextureUsage {
                sampled: true,
                ..TextureUsage::NONE
            },
        ))
        .expect("tex");
    let view = host
        .create_texture_view(&TextureViewDesc::level_zero(tex, Format::R8G8B8A8Unorm))
        .expect("view");
    let buf = host
        .create_buffer(&BufferDesc::new(1024, BufferUsage::CONSTANT))
        .expect("buf");
    let bda = host.buffer_address(buf).expect("bda");
    let live_buf = BufferView::raw(bda, 64);
    let tok_tex = reg
        .intern_xbox_token(
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            Descriptor::Texture(view),
            None,
        )
        .expect("tex tok");
    let tok_buf = reg
        .intern_xbox_token_with_meta(
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            Descriptor::Buffer(live_buf),
            None,
            None,
        )
        .expect("buf tok");
    let null = Descriptor::Buffer(BufferView::raw(0, 0));

    let HeapCpuBacking::Owned(ref backing) = entry.cpu_backing else {
        unreachable!();
    };
    let mut left = Vec::new();

    // 1. Initial populate: mixed table texture token + inline buffer view token.
    backing.get(0).unwrap().write_words(tok_tex);
    backing.get(1).unwrap().write_words(tok_buf);
    backing.get(5).unwrap().write_words(tok_tex);
    assert!(reg.sync_heap_runs(&*host, &entry, &[0..16], "heap_scan", &mut left, None, None));
    assert_eq!(
        entry.slots.read().unwrap()[0],
        CpuDescriptorSlot::Shader(Descriptor::Texture(view))
    );
    assert_eq!(
        entry.slots.read().unwrap()[1],
        CpuDescriptorSlot::Shader(Descriptor::Buffer(live_buf))
    );
    assert_eq!(
        entry.slots.read().unwrap()[5],
        CpuDescriptorSlot::Shader(Descriptor::Texture(view))
    );

    // 2. Unchanged resync is a clean no-op.
    assert!(reg.sync_heap_runs(&*host, &entry, &[0..16], "heap_scan", &mut left, None, None));

    // 3. Clear-only sync (changed is empty, cleared is non-empty).
    backing.get(5).unwrap().write_words([0; 4]);
    assert!(reg.sync_heap_runs(&*host, &entry, &[0..16], "heap_scan", &mut left, None, None));
    assert_eq!(
        entry.slots.read().unwrap()[5],
        CpuDescriptorSlot::Shader(null)
    );
    assert_eq!(entry.last_synced.get(5), Some(0));

    // 4. Mark buffer range dead and overwrite slot 1 with a previously interned token at dead BDA,
    //    then resync.
    let dead_buf = BufferView::raw(bda + 256, 64);
    let tok_dead = reg
        .intern_xbox_token_with_meta(
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            Descriptor::Buffer(dead_buf),
            None,
            None,
        )
        .expect("dead tok");
    reg.invalidate_buffer_views(&[(bda + 256, 128)]);
    backing.get(1).unwrap().write_words(tok_dead);
    backing.get(8).unwrap().write_words(tok_buf);
    backing.get(9).unwrap().write_words(tok_buf);
    assert!(reg.sync_heap_runs(&*host, &entry, &[0..16], "heap_scan", &mut left, None, None));
    assert_eq!(
        entry.slots.read().unwrap()[1],
        CpuDescriptorSlot::Shader(null)
    );
    assert_eq!(
        entry.slots.read().unwrap()[8],
        CpuDescriptorSlot::Shader(Descriptor::Buffer(live_buf))
    );
    assert_eq!(
        entry.slots.read().unwrap()[9],
        CpuDescriptorSlot::Shader(Descriptor::Buffer(live_buf))
    );
}

#[test]
fn changed_pages_and_pair_match_reference_across_sorted_unsorted_and_overlapping_streams() {
    use std::collections::HashSet;

    fn reference(
        seen: &mut (u64, HashSet<usize>),
        address: usize,
        slots: &[u32],
        frame: u64,
    ) -> (u64, u64) {
        const PAGE: usize = 4096;
        let base_page = address / PAGE;
        let mut unique: Vec<usize> = slots
            .iter()
            .map(|&slot| (address + slot as usize * DESCRIPTOR_HANDLE_INCREMENT) / PAGE - base_page)
            .collect();
        unique.sort_unstable();
        unique.dedup();
        if seen.0 != frame {
            seen.0 = frame;
            seen.1.clear();
        }
        let mut first = 0u64;
        for &page in &unique {
            if seen.1.insert(page) {
                first += 1;
            }
        }
        (unique.len() as u64, first)
    }

    let single_page: Vec<u32> = (0..128u32).collect();
    let multi_sorted: Vec<u32> = (0..512u32).step_by(3).collect();
    let unsorted: Vec<u32> = vec![300, 5, 5, 127, 128, 256, 2, 129, 300, 1024, 64, 63];
    let pair_a: Vec<u32> = vec![0, 1, 2, 127, 128, 200, 260, 512];
    let pair_b: Vec<u32> = vec![2, 64, 127, 129, 255, 256, 512, 640];

    for address in [0usize, 4096 * 7 + 2048] {
        let entry = test_entry(2048);
        let mut ref_state = (0u64, HashSet::new());

        for (label, frame, slots) in [
            ("empty", 1u64, &[][..]),
            ("single_page_128", 1, &single_page[..]),
            ("single_page_repeat", 1, &single_page[..]),
            ("multi_sorted", 1, &multi_sorted[..]),
            ("unsorted", 1, &unsorted[..]),
            ("unsorted_next_frame", 2, &unsorted[..]),
            ("single_page_next_frame", 2, &single_page[..]),
        ] {
            let expected = reference(&mut ref_state, address, slots, frame);
            let actual =
                super::tracked::changed_pages(&entry, address, slots.iter().copied(), frame);
            assert_eq!(actual, expected, "{label} addr={address:#x} frame={frame}");
        }

        // Overlapping sorted streams via `changed_pages_pair`.
        let mut combined = pair_a.clone();
        combined.extend_from_slice(&pair_b);
        for frame in [3u64, 3, 4] {
            let expected = reference(&mut ref_state, address, &combined, frame);
            let actual = super::tracked::changed_pages_pair(
                &entry,
                address,
                pair_a.iter().copied(),
                pair_b.iter().copied(),
                frame,
            );
            assert_eq!(
                actual, expected,
                "changed_pages_pair addr={address:#x} frame={frame}"
            );
        }
    }
}

#[test]
fn readable_slot_runs_inline_empty_single_and_multi_run_equivalence() {
    use super::registry::ReadableSlotRuns;
    use crate::exports::GuestMemoryPin;

    struct CountPin(Arc<AtomicUsize>);
    impl GuestMemoryPin for CountPin {}
    impl Drop for CountPin {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::Relaxed);
        }
    }

    // Empty case.
    let empty = ReadableSlotRuns::Empty;
    assert!(matches!(empty, ReadableSlotRuns::Empty));
    assert!(empty.is_empty());
    assert_eq!(empty.len(), 0);
    assert_eq!(empty.into_iter().count(), 0);

    // Single-run case stays inline (`One`).
    let dropped = Arc::new(AtomicUsize::new(0));
    let mut single = ReadableSlotRuns::Empty;
    single.push((0x1000, 0, 8, Some(Box::new(CountPin(Arc::clone(&dropped))))));
    assert!(matches!(single, ReadableSlotRuns::One(_)));
    assert_eq!(single.len(), 1);
    assert_eq!((single[0].0, single[0].1, single[0].2), (0x1000, 0, 8));
    let collected: Vec<_> = single.into_iter().map(|(a, s, c, _)| (a, s, c)).collect();
    assert_eq!(collected, vec![(0x1000, 0, 8)]);
    assert_eq!(dropped.load(Ordering::Relaxed), 1);

    // Multi-run case promotes to `Many` and drops all pins.
    let dropped_multi = Arc::new(AtomicUsize::new(0));
    let mut multi = ReadableSlotRuns::Empty;
    multi.push((
        0x1000,
        0,
        4,
        Some(Box::new(CountPin(Arc::clone(&dropped_multi)))),
    ));
    multi.push((
        0x2000,
        128,
        2,
        Some(Box::new(CountPin(Arc::clone(&dropped_multi)))),
    ));
    multi.push((
        0x3000,
        256,
        6,
        Some(Box::new(CountPin(Arc::clone(&dropped_multi)))),
    ));
    assert!(matches!(multi, ReadableSlotRuns::Many(_)));
    assert_eq!(multi.len(), 3);
    assert_eq!(
        multi
            .as_slice()
            .iter()
            .map(|&(a, s, c, _)| (a, s, c))
            .collect::<Vec<_>>(),
        vec![(0x1000, 0, 4), (0x2000, 128, 2), (0x3000, 256, 6)]
    );
    let collected_multi: Vec<_> = multi.into_iter().map(|(a, s, c, _)| (a, s, c)).collect();
    assert_eq!(
        collected_multi,
        vec![(0x1000, 0, 4), (0x2000, 128, 2), (0x3000, 256, 6)]
    );
    assert_eq!(dropped_multi.load(Ordering::Relaxed), 3);
}

#[test]
fn dead_buffer_ranges_interval_cache_matches_contains_address() {
    use super::registry::{DeadBufferRanges, is_dead_buffer_cached};

    let mut dead = DeadBufferRanges::default();
    dead.insert_range(0x2000, 0x1000); // [0x2000, 0x3000)
    dead.insert_range(0x8000, 0x0400); // [0x8000, 0x8400)
    dead.insert_range(0x1_0000, 0x2000); // [0x1_0000, 0x1_2000)

    let (min_addr, max_end) = dead.bounding_span().expect("span");
    let dead_ctx = Some((&dead, min_addr, max_end));
    let mut cached = None;

    let probes = [
        0u64,
        0x1FFF,
        0x2000,
        0x2500,
        0x2FFF,
        0x3000,
        0x4000,
        0x7FFF,
        0x8000,
        0x8200,
        0x83FF,
        0x8400,
        0x9000,
        0xFFFF,
        0x1_0000,
        0x1_1FFF,
        0x1_2000,
        u64::MAX,
    ];
    for &addr in &probes {
        let expected = dead.contains_address(addr);
        assert_eq!(
            is_dead_buffer_cached(dead_ctx, &mut cached, addr),
            expected,
            "addr={addr:#x}"
        );
        let (lo, hi, is_dead) = dead.lookup_address_interval(addr);
        assert_eq!(is_dead, expected, "interval is_dead addr={addr:#x}");
        if addr < u64::MAX {
            assert!(
                lo <= addr && addr < hi,
                "addr={addr:#x} not in [{lo:#x}, {hi:#x})"
            );
        }
    }

    // Sequential live addresses inside a gap between dead intervals hit the same cached interval.
    let mut gap_cache = None;
    assert!(!is_dead_buffer_cached(dead_ctx, &mut gap_cache, 0x3000));
    assert_eq!(gap_cache, Some((0x3000, 0x8000, false)));
    assert!(!is_dead_buffer_cached(dead_ctx, &mut gap_cache, 0x5555));
    assert_eq!(gap_cache, Some((0x3000, 0x8000, false)));
    assert!(is_dead_buffer_cached(dead_ctx, &mut gap_cache, 0x8100));
    assert_eq!(gap_cache, Some((0x8000, 0x8400, true)));
    assert!(is_dead_buffer_cached(dead_ctx, &mut gap_cache, 0x83FF));
    assert_eq!(gap_cache, Some((0x8000, 0x8400, true)));

    // Empty dead_ctx always returns false without mutating cache.
    let mut none_cache = None;
    assert!(!is_dead_buffer_cached(None, &mut none_cache, 0x2500));
    assert_eq!(none_cache, None);
}
