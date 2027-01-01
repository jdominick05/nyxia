//! Unit tests for dynamic reserved/sparse SRV mip-floor computation, in-place descriptor token
//! and heap-slot retargeting, and view-scoped timeline-gated deferred destruction (`#1368`).

use std::collections::HashSet;

use super::*;
use crate::device::descriptors::write_shader_descriptor;
use crate::device::resources::effective_resident_mip_range;
use crate::device::xbox_slots::{XboxCreateSrvXTrace, xbox_create_shader_resource_view_x_inner};
use crate::heap::{DESCRIPTOR_HANDLE_INCREMENT, decode_xbox_desc_token};
use crate::types::{D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV};

fn read_slot_words(entry: &crate::heap::HeapEntry, slot: u32) -> [u64; 4] {
    let base = entry.cpu_base() + slot as usize * DESCRIPTOR_HANDLE_INCREMENT;
    // SAFETY: `entry` owns its aligned 32-byte slot storage for the duration of the test.
    unsafe { std::ptr::read_unaligned(base as *const [u64; 4]) }
}

fn write_slot_words(entry: &crate::heap::HeapEntry, slot: u32, words: [u64; 4]) {
    let base = entry.cpu_base() + slot as usize * DESCRIPTOR_HANDLE_INCREMENT;
    // SAFETY: `entry` owns its aligned 32-byte slot storage for the duration of the test.
    unsafe { std::ptr::write_unaligned(base as *mut [u64; 4], words) };
}

fn make_xbox_test_device(host: Arc<dyn HostGpu>) -> ComPtr<ID3D12Device> {
    create_device_with_callbacks_and_origin(host, None, None, None, None, None, DeviceOrigin::Xbox)
}

fn test_cbv_srv_uav_heap(
    dev: &ID3D12Device,
    host: &Arc<dyn HostGpu>,
    num_descriptors: u32,
) -> (Arc<crate::heap::HeapEntry>, DescriptorHeapId) {
    let mut entry = new_test_heap_entry(host, num_descriptors);
    Arc::get_mut(&mut entry).expect("unique").last_synced =
        vec![0u64; num_descriptors as usize].into();
    let host_heap = entry.host_heap_id().expect("host heap");
    let _id = dev
        .state
        .descriptors
        .insert(Arc::clone(&entry))
        .expect("register heap");
    (entry, host_heap)
}

fn make_2d_mip_texture_desc(width: u64, height: u32, mips: u16) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        alignment: 0,
        width,
        height,
        depth_or_array_size: 1,
        mip_levels: mips,
        format: DXGI_FORMAT_R8G8B8A8_UNORM,
        sample_desc: DXGI_SAMPLE_DESC {
            count: 1,
            quality: 0,
        },
        layout: 0,
        flags: 0,
    }
}

fn create_mip_view(
    host: &dyn HostGpu,
    texture: TextureId,
    base_mip: u32,
    mip_count: u32,
) -> (TextureViewId, TextureViewDesc) {
    let desc = TextureViewDesc {
        texture,
        dimension: TextureViewDimension::D2,
        format: Format::R8G8B8A8Unorm,
        aspect: gantry_host_api::resource::TextureAspect::Color,
        base_mip,
        mip_count,
        base_layer: 0,
        layer_count: 1,
    };
    let id = host.create_texture_view(&desc).expect("view");
    (id, desc)
}

#[test]
fn effective_resident_mip_range_handles_contiguous_tails_holes_and_unmapped() {
    assert_eq!(effective_resident_mip_range(0, 0, |_| true), None);
    assert_eq!(effective_resident_mip_range(0, 8, |_| false), None);

    // Full residency.
    assert_eq!(effective_resident_mip_range(0, 8, |_| true), Some((0, 8)));

    // Coarse tail 3..8 mapped.
    assert_eq!(effective_resident_mip_range(0, 8, |m| m >= 3), Some((3, 5)));

    // Mip 0 evicted (1..8 mapped).
    assert_eq!(effective_resident_mip_range(0, 8, |m| m >= 1), Some((1, 7)));

    // Non-contiguous hole: mip 0 mapped, mip 1 unmapped, mips 2..8 mapped -> picks 2..8.
    assert_eq!(
        effective_resident_mip_range(0, 8, |m| m == 0 || m >= 2),
        Some((2, 6))
    );

    // Tail unmapped (only 2..4 mapped out of 0..8) -> falls back to first resident mip 2.
    assert_eq!(
        effective_resident_mip_range(0, 8, |m| (2..4).contains(&m)),
        Some((2, 6))
    );

    // Requested subrange [2..5) with only 3..5 resident -> (3, 2).
    assert_eq!(effective_resident_mip_range(2, 3, |m| m >= 3), Some((3, 2)));

    // Single-mip request.
    assert_eq!(effective_resident_mip_range(4, 1, |m| m == 4), Some((4, 1)));
    assert_eq!(effective_resident_mip_range(4, 1, |m| m != 4), None);
}

#[test]
fn rebind_texture_view_updates_tokens_and_srv_slots_without_touching_uavs_or_bytes() {
    let raw = Arc::new(DestroyTrackingHost::new());
    let host: Arc<dyn HostGpu> = Arc::clone(&raw) as Arc<dyn HostGpu>;
    let dev = make_xbox_test_device(Arc::clone(&host));
    let (heap, host_heap) = test_cbv_srv_uav_heap(&dev, &host, 8);
    let rd = make_2d_mip_texture_desc(256, 256, 8);
    let (entry, _, _) =
        resolve_or_create_xbox_texture(&dev.state, &rd, 0x10_0000, DXGI_FORMAT_UNKNOWN, true)
            .expect("inline texture");

    let (v0, _) = create_mip_view(&*host, entry.texture_id, 0, 8);
    let (v3, _) = create_mip_view(&*host, entry.texture_id, 3, 5);
    let (v1, _) = create_mip_view(&*host, entry.texture_id, 1, 7);
    let (uav, _) = create_mip_view(&*host, entry.texture_id, 0, 1);

    // Write SRV v0 into contiguous slots 0 and 1, UAV into slot 2, and keep slot 3 for copies.
    assert!(write_shader_descriptor(
        &dev.state,
        &heap,
        0,
        Descriptor::Texture(v0)
    ));
    assert!(write_shader_descriptor(
        &dev.state,
        &heap,
        1,
        Descriptor::Texture(v0)
    ));
    assert!(write_shader_descriptor(
        &dev.state,
        &heap,
        2,
        Descriptor::StorageTexture(uav)
    ));
    // Also place a StorageTexture sharing v0's handle ID in slot 4 to prove storage views are
    // strictly skipped even on ID collision.
    assert!(write_shader_descriptor(
        &dev.state,
        &heap,
        4,
        Descriptor::StorageTexture(v0)
    ));

    let token_words_v0 = read_slot_words(&heap, 0);
    let (tok_id, tok_gen, _) = decode_xbox_desc_token(token_words_v0).expect("valid xbox token");

    // Pre-intern v3 directly so rebind exercises the existing-dedup-entry path too.
    let v3_direct_words = dev
        .state
        .descriptors
        .intern_xbox_token(
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            Descriptor::Texture(v3),
            None,
        )
        .expect("intern v3");
    let (v3_tok_id, v3_tok_gen, _) = decode_xbox_desc_token(v3_direct_words).expect("v3 token");

    let _ = raw.take_write_descs();
    let _ = raw.take_written_ranges();

    // 1. Rebind v0 -> v3.
    let rebound = dev.state.descriptors.rebind_texture_view(&*host, v0, v3);
    assert_eq!(rebound, 2);
    // Guest-visible 32-byte token bytes stay identical.
    assert_eq!(read_slot_words(&heap, 0), token_words_v0);
    assert_eq!(read_slot_words(&heap, 1), token_words_v0);
    // Host received contiguous write + descriptors_written notification.
    assert_eq!(
        raw.take_write_descs(),
        vec![(
            host_heap,
            0,
            vec![Descriptor::Texture(v3), Descriptor::Texture(v3)]
        )]
    );
    assert_eq!(
        raw.take_written_ranges(),
        vec![DescriptorRange::new(host_heap, 0, 2)]
    );
    // Mirror & StorageTexture slots.
    {
        let slots = heap.slots.read().unwrap_or_else(|p| p.into_inner());
        assert_eq!(slots[0], CpuDescriptorSlot::Shader(Descriptor::Texture(v3)));
        assert_eq!(slots[1], CpuDescriptorSlot::Shader(Descriptor::Texture(v3)));
        assert_eq!(
            slots[2],
            CpuDescriptorSlot::Shader(Descriptor::StorageTexture(uav))
        );
        assert_eq!(
            slots[4],
            CpuDescriptorSlot::Shader(Descriptor::StorageTexture(v0))
        );
    }
    // Future sync_heap_range of a guest copy of v0's token bytes resolves to v3.
    write_slot_words(&heap, 3, token_words_v0);
    let _ = raw.take_write_descs();
    assert!(
        dev.state
            .descriptors
            .sync_heap_range(&*host, &heap, 3, 1, "test")
    );
    assert_eq!(
        heap.slots.read().unwrap_or_else(|p| p.into_inner())[3],
        CpuDescriptorSlot::Shader(Descriptor::Texture(v3))
    );
    assert_eq!(
        raw.take_write_descs(),
        vec![(host_heap, 3, vec![Descriptor::Texture(v3)])]
    );
    // Both original v0 token and pre-interned v3 token stay live.
    assert!(dev.state.descriptors.is_token_live(
        tok_id,
        tok_gen,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
    ));
    assert!(dev.state.descriptors.is_token_live(
        v3_tok_id,
        v3_tok_gen,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
    ));

    // 2. Repeated rebind cycle: v3 -> v0 -> v1 (keeps both tokens and dedup consistent).
    assert_eq!(dev.state.descriptors.rebind_texture_view(&*host, v3, v0), 3);
    assert_eq!(dev.state.descriptors.rebind_texture_view(&*host, v0, v1), 3);
    assert_eq!(read_slot_words(&heap, 0), token_words_v0);
    // StorageTexture(v0) in slot 4 stayed untouched through the entire cycle.
    {
        let slots = heap.slots.read().unwrap_or_else(|p| p.into_inner());
        assert_eq!(slots[0], CpuDescriptorSlot::Shader(Descriptor::Texture(v1)));
        assert_eq!(slots[1], CpuDescriptorSlot::Shader(Descriptor::Texture(v1)));
        assert_eq!(slots[3], CpuDescriptorSlot::Shader(Descriptor::Texture(v1)));
        assert_eq!(
            slots[4],
            CpuDescriptorSlot::Shader(Descriptor::StorageTexture(v0))
        );
    }
    // Guest copy of original v0 token bytes now resolves straight to v1.
    write_slot_words(&heap, 5, token_words_v0);
    assert!(
        dev.state
            .descriptors
            .sync_heap_range(&*host, &heap, 5, 1, "test")
    );
    assert_eq!(
        heap.slots.read().unwrap_or_else(|p| p.into_inner())[5],
        CpuDescriptorSlot::Shader(Descriptor::Texture(v1))
    );
    // Guest copy of v3's pre-interned token also resolves to v1.
    write_slot_words(&heap, 6, v3_direct_words);
    assert!(
        dev.state
            .descriptors
            .sync_heap_range(&*host, &heap, 6, 1, "test")
    );
    assert_eq!(
        heap.slots.read().unwrap_or_else(|p| p.into_inner())[6],
        CpuDescriptorSlot::Shader(Descriptor::Texture(v1))
    );

    // Invalidating v1 invalidates BOTH tokens that moved into view_to_tokens[v1].
    let dead = HashSet::from([v1]);
    assert_eq!(
        dev.state.descriptors.invalidate_texture_view_tokens(&dead),
        2
    );
    assert!(!dev.state.descriptors.is_token_live(
        tok_id,
        tok_gen,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
    ));
    assert!(!dev.state.descriptors.is_token_live(
        v3_tok_id,
        v3_tok_gen,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
    ));
    // Rebinding onto a retired view must be refused.
    assert_eq!(
        dev.state.descriptors.rebind_texture_view(&*host, uav, v1),
        0
    );
}

#[test]
fn refresh_srv_views_full_residency_cycle_and_deferred_destroy() {
    let raw = Arc::new(DestroyTrackingHost::new());
    let host: Arc<dyn HostGpu> = Arc::clone(&raw) as Arc<dyn HostGpu>;
    let dev = make_xbox_test_device(Arc::clone(&host));
    let cache = &dev.state.xbox_inline_textures;
    let descriptors = &dev.state.descriptors;
    let timeline = &dev.state.device_timeline;
    let fence = host.create_fence(0).expect("fence");
    let queue = Arc::new(ScratchBufferReaper::new(Arc::clone(&host), fence));
    timeline.register_queue(&queue);

    let (heap, host_heap) = test_cbv_srv_uav_heap(&dev, &host, 4);
    let rd = make_2d_mip_texture_desc(256, 256, 8);
    let (entry, _, _) =
        resolve_or_create_xbox_texture(&dev.state, &rd, 0x20_0000, DXGI_FORMAT_UNKNOWN, false)
            .expect("inline texture");

    // Non-opted-in texture stays absent from tracked_srv_views.
    let (untracked_view, untracked_desc) = create_mip_view(&*host, entry.texture_id, 0, 8);
    cache.register_srv_view_if_tracked(entry.texture_id, untracked_view, untracked_desc, 0);
    assert!(
        cache
            .tracked_srv_views_for_texture(entry.texture_id)
            .is_empty()
    );

    // Opt in a second texture for dynamic SRV refresh.
    let (tracked_entry, _, _) =
        resolve_or_create_xbox_texture(&dev.state, &rd, 0x30_0000, DXGI_FORMAT_UNKNOWN, false)
            .expect("tracked texture");
    let (v0, req_desc) = create_mip_view(&*host, tracked_entry.texture_id, 0, 8);
    assert!(write_shader_descriptor(
        &dev.state,
        &heap,
        0,
        Descriptor::Texture(v0)
    ));
    cache.register_srv_view(tracked_entry.texture_id, v0, req_desc, 0);
    let original_token_words = read_slot_words(&heap, 0);

    // Pin a recording epoch AND record an in-flight submitted ticket so v0 cannot be destroyed
    // until BOTH the recording epoch releases AND the GPU completes ticket 1.
    let epoch = timeline.pin_recording_epoch();
    queue.record_submitted(1);

    // 1. All unmapped -> effective_resident_mip_range returns None -> keeps applied_base_mip=0 (no-op).
    let refreshed = cache.refresh_srv_views_for_texture(
        &*host,
        descriptors,
        tracked_entry.texture_id,
        |base, count| effective_resident_mip_range(base, count, |_| false),
    );
    assert_eq!(refreshed, 0);
    assert_eq!(cache.pending_retired_view_count(), 0);

    // 2. Coarse mips 3..8 bind -> SRV refreshes from 0 -> 3.
    let _ = raw.take_write_descs();
    let refreshed = cache.refresh_srv_views_for_texture(
        &*host,
        descriptors,
        tracked_entry.texture_id,
        |base, count| effective_resident_mip_range(base, count, |m| m >= 3),
    );
    assert_eq!(refreshed, 1);
    let tracked = cache.tracked_srv_views_for_texture(tracked_entry.texture_id);
    assert_eq!(tracked.len(), 1);
    let v3 = tracked[0].view_id;
    assert_ne!(v3, v0);
    assert_eq!(tracked[0].applied_base_mip, 3);
    assert_eq!(tracked[0].requested_desc, req_desc);
    assert_eq!(read_slot_words(&heap, 0), original_token_words);
    assert_eq!(
        raw.take_write_descs(),
        vec![(host_heap, 0, vec![Descriptor::Texture(v3)])]
    );
    assert!(descriptors.is_texture_view_retired(v0));
    assert_eq!(cache.pending_retired_view_count(), 1);
    // v0 must NOT be destroyed while recording epoch is pinned.
    assert_eq!(cache.reap_completed(&*host), 0);
    assert!(!raw.destroyed_views().contains(&v0));

    // Repeating with the same residency is a no-op.
    assert_eq!(
        cache.refresh_srv_views_for_texture(
            &*host,
            descriptors,
            tracked_entry.texture_id,
            |base, count| effective_resident_mip_range(base, count, |m| m >= 3),
        ),
        0
    );

    // Releasing the epoch alone must still wait on in-flight GPU ticket 1.
    timeline.release_recording_epoch(epoch);
    assert_eq!(cache.reap_completed(&*host), 0);
    assert!(!raw.destroyed_views().contains(&v0));

    // 3. Mips 0..8 bind -> SRV refreshes back from 3 -> 0 (unclamps!).
    let refreshed = cache.refresh_srv_views_for_texture(
        &*host,
        descriptors,
        tracked_entry.texture_id,
        |base, count| effective_resident_mip_range(base, count, |_| true),
    );
    assert_eq!(refreshed, 1);
    let v0_new = cache.tracked_srv_views_for_texture(tracked_entry.texture_id)[0].view_id;
    assert_ne!(v0_new, v3);
    assert_eq!(
        cache.tracked_srv_views_for_texture(tracked_entry.texture_id)[0].applied_base_mip,
        0
    );
    assert_eq!(read_slot_words(&heap, 0), original_token_words);

    // 4. unmap_where evicts mip 0 (1..8 mapped) -> SRV refreshes from 0 -> 1.
    let refreshed = cache.refresh_srv_views_for_texture(
        &*host,
        descriptors,
        tracked_entry.texture_id,
        |base, count| effective_resident_mip_range(base, count, |m| m >= 1),
    );
    assert_eq!(refreshed, 1);
    let v1 = cache.tracked_srv_views_for_texture(tracked_entry.texture_id)[0].view_id;
    assert_ne!(v1, v0_new);
    assert_eq!(
        cache.tracked_srv_views_for_texture(tracked_entry.texture_id)[0].applied_base_mip,
        1
    );
    assert_eq!(read_slot_words(&heap, 0), original_token_words);
    assert_eq!(
        heap.slots.read().unwrap_or_else(|p| p.into_inner())[0],
        CpuDescriptorSlot::Shader(Descriptor::Texture(v1))
    );

    // Future sync_heap_range of original guest token bytes resolves straight to v1.
    write_slot_words(&heap, 1, original_token_words);
    assert!(descriptors.sync_heap_range(&*host, &heap, 1, 1, "test"));
    assert_eq!(
        heap.slots.read().unwrap_or_else(|p| p.into_inner())[1],
        CpuDescriptorSlot::Shader(Descriptor::Texture(v1))
    );

    // Signal GPU ticket completion -> pending retired views are destroyed and cleared.
    host.signal_fence(fence, 1).expect("signal");
    let _ = cache.reap_completed(&*host);
    let destroyed = raw.destroyed_views();
    assert!(destroyed.contains(&v0));
    assert!(destroyed.contains(&v3));
    assert!(destroyed.contains(&v0_new));
    assert!(!destroyed.contains(&v1));
    assert_eq!(cache.pending_retired_view_count(), 0);
    assert!(!descriptors.is_texture_view_retired(v0));
    assert!(!descriptors.is_texture_view_retired(v3));
    assert!(!descriptors.is_texture_view_retired(v0_new));

    // Verify tracked_srv_views cleans up on LRU eviction (cap = 1).
    cache.set_limits(0, 1);
    let _ = resolve_or_create_xbox_texture(&dev.state, &rd, 0x40_0000, DXGI_FORMAT_UNKNOWN, false)
        .expect("evicting texture");
    let _ = resolve_or_create_xbox_texture(&dev.state, &rd, 0x50_0000, DXGI_FORMAT_UNKNOWN, false)
        .expect("evicting texture 2");
    assert!(
        cache
            .tracked_srv_views_for_texture(tracked_entry.texture_id)
            .is_empty()
    );
}

#[test]
fn register_srv_view_if_tracked_tracks_only_after_enable_and_handles_view_desc_in_slot70() {
    let raw = Arc::new(DestroyTrackingHost::new());
    let host: Arc<dyn HostGpu> = Arc::clone(&raw) as Arc<dyn HostGpu>;
    let dev = make_xbox_test_device(Arc::clone(&host));
    let dev_ptr = dev.as_void_ptr();
    let cache = &dev.state.xbox_inline_textures;
    let (heap, _) = test_cbv_srv_uav_heap(&dev, &host, 4);

    let rd = make_2d_mip_texture_desc(128, 128, 4);
    let (entry, _, _) =
        resolve_or_create_xbox_texture(&dev.state, &rd, 0x60_0000, DXGI_FORMAT_UNKNOWN, false)
            .expect("inline texture");
    cache.enable_srv_view_tracking(entry.texture_id);

    let srv_desc = D3D12_SHADER_RESOURCE_VIEW_DESC_X {
        format: DXGI_FORMAT_R8G8B8A8_UNORM,
        view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        shader_4_component_mapping: 0x1688,
        _pad0: 0,
        first_element_or_mip: (4u64 << 32) | 0,
        num_elements_or_mips: 0,
        structure_byte_stride: 0,
        flags: 0,
        _pad1: 0,
        gpu_virtual_address: 0x60_0000,
        metadata: 0,
        reserved: [0; 3],
    };
    let dest = D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: heap.cpu_base(),
    };
    let mut trace = XboxCreateSrvXTrace {
        desc: None,
        status: "",
        inline_meta: None,
    };
    // SAFETY: Valid device pointer, local stack descriptors, and live heap handle.
    let hr = unsafe {
        xbox_create_shader_resource_view_x_inner(dev_ptr, &rd, &srv_desc, dest, &mut trace)
    };
    assert_eq!(hr, S_OK);
    let tracked = cache.tracked_srv_views_for_texture(entry.texture_id);
    assert_eq!(tracked.len(), 1);
    assert_eq!(tracked[0].applied_base_mip, 0);
    assert_eq!(tracked[0].requested_desc.base_mip, 0);
    assert_eq!(tracked[0].requested_desc.mip_count, 4);
}
