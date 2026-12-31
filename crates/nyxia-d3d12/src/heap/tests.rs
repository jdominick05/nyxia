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
        uav_subresources: Default::default(),
        buffer_view_meta: Default::default(),
        last_reconciled_shadow_gen: AtomicU64::new(0),
        last_synced: Mutex::new(Vec::new()),
        cpu_backing: HeapCpuBacking::Owned(OwnedHeapBacking::Heap(storage)),
        com_ptr: AtomicUsize::new(0),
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
        uav_subresources: Default::default(),
        buffer_view_meta: Default::default(),
        last_reconciled_shadow_gen: AtomicU64::new(0),
        last_synced: Mutex::new(Vec::new()),
        cpu_backing: HeapCpuBacking::Placed(PlacementBacking {
            address,
            byte_len: count as usize * DESCRIPTOR_HANDLE_INCREMENT,
        }),
        com_ptr: AtomicUsize::new(0),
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
            uav_subresources: Default::default(),
            buffer_view_meta: Default::default(),
            last_reconciled_shadow_gen: AtomicU64::new(0),
            last_synced: Mutex::new(Vec::new()),
            cpu_backing: HeapCpuBacking::Placed(PlacementBacking { address, byte_len }),
            com_ptr: AtomicUsize::new(0),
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
                uav_subresources: Default::default(),
                buffer_view_meta: Default::default(),
                last_reconciled_shadow_gen: AtomicU64::new(0),
                last_synced: Mutex::new(vec![0u64; 4]),
                cpu_backing: HeapCpuBacking::Placed(PlacementBacking {
                    address: *addr,
                    byte_len: *byte_len,
                }),
                com_ptr: AtomicUsize::new(0),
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
                uav_subresources: Default::default(),
                buffer_view_meta: Default::default(),
                last_reconciled_shadow_gen: AtomicU64::new(0),
                last_synced: Mutex::new(vec![0u64; 4]),
                cpu_backing: HeapCpuBacking::Owned(OwnedHeapBacking::Heap(storage)),
                com_ptr: AtomicUsize::new(0),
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
        assert_eq!(
            entry.last_synced.lock().unwrap()[0],
            0,
            "placed={is_placed}"
        );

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
            .map(HashSet::len),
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
                    uav_subresources: Default::default(),
                    buffer_view_meta: Default::default(),
                    last_reconciled_shadow_gen: AtomicU64::new(0),
                    last_synced: Mutex::new(vec![packed_w1, 0, 0, 0]),
                    cpu_backing: HeapCpuBacking::Placed(PlacementBacking {
                        address: *addr,
                        byte_len: *byte_len,
                    }),
                    com_ptr: AtomicUsize::new(0),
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
                    uav_subresources: Default::default(),
                    buffer_view_meta: Default::default(),
                    last_reconciled_shadow_gen: AtomicU64::new(0),
                    last_synced: Mutex::new(vec![packed_w1, 0, 0, 0]),
                    cpu_backing: HeapCpuBacking::Owned(OwnedHeapBacking::Heap(storage)),
                    com_ptr: AtomicUsize::new(0),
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
                entry.last_synced.lock().unwrap()[0],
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
                entry.last_synced.lock().unwrap()[0],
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
        entry.last_synced = Mutex::new(vec![0; 4]);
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
    let synced = || entry.last_synced.lock().unwrap()[0];
    let sync = || registry.sync_heap_range(&*host, &entry, 0, 4, "test");
    let candidates = || {
        let (mut changed, mut cleared) = (Vec::new(), Vec::new());
        DescriptorRegistry::collect_slot_changes(
            memory.as_ptr().cast::<[AtomicU64; 4]>(),
            0,
            4,
            &entry.last_synced.lock().unwrap(),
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
        entry.last_synced = Mutex::new(vec![0; count as usize]);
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
    let mirrored = |slot: u32| entry.last_synced.lock().unwrap()[slot as usize] == token[1];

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
