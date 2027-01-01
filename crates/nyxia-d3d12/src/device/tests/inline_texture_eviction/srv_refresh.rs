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

#[test]
fn rebind_partial_write_failure_scrubs_to_null_or_refuses_retire_without_uaf() {
    use crate::heap::RebindOutcome;

    let raw = Arc::new(DestroyTrackingHost::new());
    let host: Arc<dyn HostGpu> = Arc::clone(&raw) as Arc<dyn HostGpu>;
    let dev = make_xbox_test_device(Arc::clone(&host));
    let cache = &dev.state.xbox_inline_textures;
    let descriptors = &dev.state.descriptors;
    let (heap, host_heap) = test_cbv_srv_uav_heap(&dev, &host, 8);
    let rd = make_2d_mip_texture_desc(128, 128, 4);
    let (entry, _, _) =
        resolve_or_create_xbox_texture(&dev.state, &rd, 0x70_0000, DXGI_FORMAT_UNKNOWN, false)
            .expect("inline texture");

    let null_desc = Descriptor::Buffer(BufferView::raw(0, 0));

    // Subcase A: `new_view` write fails on slot 1, null scrub succeeds -> slot 1 nulled,
    // `old_view` safely retired, and next `sync_heap_range` restores `new_view`.
    let (v0_a, req_a) = create_mip_view(&*host, entry.texture_id, 0, 4);
    let (v2_a, _) = create_mip_view(&*host, entry.texture_id, 2, 2);
    assert!(write_shader_descriptor(
        &dev.state,
        &heap,
        0,
        Descriptor::Texture(v0_a)
    ));
    assert!(write_shader_descriptor(
        &dev.state,
        &heap,
        1,
        Descriptor::Texture(v0_a)
    ));
    cache.register_srv_view(entry.texture_id, v0_a, req_a, 0);
    let _ = raw.take_write_descs();

    raw.set_write_filter(Some(Box::new(move |first, descs| {
        let covers_slot1 = first <= 1 && first + (descs.len() as u32) > 1;
        !(covers_slot1 && descs.contains(&Descriptor::Texture(v2_a)))
    })));
    assert_eq!(
        descriptors.rebind_texture_view_and_retire(&*host, v0_a, v2_a),
        RebindOutcome::ReboundAndRetired(1)
    );
    raw.set_write_filter(None);
    assert!(descriptors.is_texture_view_retired(v0_a));
    {
        let slots = heap.slots.read().unwrap_or_else(|p| p.into_inner());
        assert_eq!(
            slots[0],
            CpuDescriptorSlot::Shader(Descriptor::Texture(v2_a))
        );
        assert_eq!(slots[1], CpuDescriptorSlot::Shader(null_desc));
    }
    // Next sync re-resolves slot 1's unchanged guest token to v2_a.
    let _ = raw.take_write_descs();
    assert!(descriptors.sync_heap_range(&*host, &heap, 1, 1, "test"));
    assert_eq!(
        heap.slots.read().unwrap_or_else(|p| p.into_inner())[1],
        CpuDescriptorSlot::Shader(Descriptor::Texture(v2_a))
    );
    assert_eq!(
        raw.take_write_descs(),
        vec![(host_heap, 1, vec![Descriptor::Texture(v2_a)])]
    );

    // Subcase B: BOTH `new_view` AND `null_desc` fail on slot 3 -> `PartialUnscrubbed`,
    // `old_view` is NOT retired and NOT destroyed by `reap_completed`!
    let (entry_b, _, _) =
        resolve_or_create_xbox_texture(&dev.state, &rd, 0x71_0000, DXGI_FORMAT_UNKNOWN, false)
            .expect("inline texture b");
    let (v0_b, req_b) = create_mip_view(&*host, entry_b.texture_id, 0, 4);
    assert!(write_shader_descriptor(
        &dev.state,
        &heap,
        2,
        Descriptor::Texture(v0_b)
    ));
    assert!(write_shader_descriptor(
        &dev.state,
        &heap,
        3,
        Descriptor::Texture(v0_b)
    ));
    cache.register_srv_view(entry_b.texture_id, v0_b, req_b, 0);

    // Fail any write touching slot 3 (both new_view and null_desc).
    raw.set_write_filter(Some(Box::new(|first, descs| {
        !(first <= 3 && first + (descs.len() as u32) > 3)
    })));
    let refreshed = cache.refresh_srv_views_for_texture(
        &*host,
        descriptors,
        entry_b.texture_id,
        |base, count| effective_resident_mip_range(base, count, |m| m >= 2),
    );
    raw.set_write_filter(None);
    assert_eq!(refreshed, 1);
    let v2_b = cache.tracked_srv_views_for_texture(entry_b.texture_id)[0].view_id;
    assert_ne!(v2_b, v0_b);
    // old_view MUST remain unretired and NOT destroyed even after reap_completed!
    assert!(!descriptors.is_texture_view_retired(v0_b));
    assert_eq!(cache.pending_retired_view_count(), 0);
    let _ = cache.reap_completed(&*host);
    assert!(!raw.destroyed_views().contains(&v0_b));
    assert!(!raw.destroyed_views().contains(&v2_b));
    // Both live slots reflect reality: slot 2 -> v2_b, slot 3 still holds v0_b.
    {
        let slots = heap.slots.read().unwrap_or_else(|p| p.into_inner());
        assert_eq!(
            slots[2],
            CpuDescriptorSlot::Shader(Descriptor::Texture(v2_b))
        );
        assert_eq!(
            slots[3],
            CpuDescriptorSlot::Shader(Descriptor::Texture(v0_b))
        );
    }
    // Both v0_b and v2_b stay retained on the entry for teardown/eviction.
    assert_eq!(cache.live_view_count_for_texture(entry_b.texture_id), 2);
    // Repeat lookup for `req_b` must return the refreshed `v2_b` without allocating a third view.
    assert_eq!(
        cache.find_cached_view(
            entry_b.texture_id,
            &crate::resource::TextureViewCacheKey::from_desc(&req_b, false)
        ),
        Some(v2_b)
    );
}

#[test]
fn concurrent_eviction_during_refresh_scrubs_orphans_and_advances_pending_tickets() {
    let raw = Arc::new(DestroyTrackingHost::new());
    let host: Arc<dyn HostGpu> = Arc::clone(&raw) as Arc<dyn HostGpu>;
    let dev = make_xbox_test_device(Arc::clone(&host));
    let cache = &dev.state.xbox_inline_textures;
    let descriptors = &dev.state.descriptors;
    let timeline = &dev.state.device_timeline;
    let fence = host.create_fence(0).expect("fence");
    let queue = Arc::new(ScratchBufferReaper::new(Arc::clone(&host), fence));
    timeline.register_queue(&queue);

    let (heap, _) = test_cbv_srv_uav_heap(&dev, &host, 4);
    let rd = make_2d_mip_texture_desc(128, 128, 4);
    let null_slot = CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView::raw(0, 0)));

    // Interleaving A: pending entry already extracted/gone -> `finish_refreshed_view` scrubs
    // `new_view` from live heaps/tokens and retires it behind a fresh post-scrub snapshot.
    let (tex_a, _, _) =
        resolve_or_create_xbox_texture(&dev.state, &rd, 0x80_0000, DXGI_FORMAT_UNKNOWN, false)
            .expect("tex_a");
    let (v_orphan, _) = create_mip_view(&*host, tex_a.texture_id, 2, 2);
    assert!(write_shader_descriptor(
        &dev.state,
        &heap,
        0,
        Descriptor::Texture(v_orphan)
    ));
    let gone_tex_id = tex_a.texture_id;
    // Evict and reap tex_a so it is absent from both `entries` and `pending_retired`
    // (`resolve_or_create_xbox_texture` already triggers a reap pass).
    cache.set_limits(0, 1);
    let (_tex_b, _, _) =
        resolve_or_create_xbox_texture(&dev.state, &rd, 0x81_0000, DXGI_FORMAT_UNKNOWN, false)
            .expect("tex_b");
    let _ = cache.reap_completed(&*host);
    assert!(raw.destroyed_textures().contains(&gone_tex_id));
    assert_eq!(cache.pending_retire_count(), 0);
    // Pin an epoch so post-scrub retirement of `v_orphan` waits before destruction.
    let epoch_a = timeline.pin_recording_epoch();
    let tickets_a = timeline.snapshot_tickets();
    // Simulate post-rebind commit discovering the pending entry is already gone.
    assert!(!cache.finish_refreshed_view(
        &*host,
        descriptors,
        gone_tex_id,
        v_orphan,
        v_orphan,
        2,
        true,
        epoch_a,
        tickets_a,
    ));
    assert_eq!(
        heap.slots.read().unwrap_or_else(|p| p.into_inner())[0],
        null_slot
    );
    assert_eq!(cache.pending_retired_view_count(), 1);
    assert!(!raw.destroyed_views().contains(&v_orphan));
    timeline.release_recording_epoch(epoch_a);
    let _ = cache.reap_completed(&*host);
    assert!(raw.destroyed_views().contains(&v_orphan));
    assert_eq!(cache.pending_retired_view_count(), 0);

    // Interleaving B: pending entry already armed in `pending_retired` with ticket 0 ->
    // `finish_refreshed_view` attaches `new_view` AND advances the entry's ticket snapshot so
    // post-rebind ticket 1 must finish before the entry is destroyed.
    let (tex_c, _, _) =
        resolve_or_create_xbox_texture(&dev.state, &rd, 0x82_0000, DXGI_FORMAT_UNKNOWN, false)
            .expect("tex_c");
    let (v_old_c, _) = create_mip_view(&*host, tex_c.texture_id, 0, 4);
    let (v_new_c, _) = create_mip_view(&*host, tex_c.texture_id, 2, 2);
    assert!(write_shader_descriptor(
        &dev.state,
        &heap,
        1,
        Descriptor::Texture(v_new_c)
    ));
    // Pin epoch while evicting tex_c so it stays armed in `pending_retired` at ticket 0.
    let evict_epoch = timeline.pin_recording_epoch();
    let (_tex_d, _, _) =
        resolve_or_create_xbox_texture(&dev.state, &rd, 0x83_0000, DXGI_FORMAT_UNKNOWN, false)
            .expect("tex_d");
    assert_eq!(cache.pending_retire_count(), 1);
    timeline.release_recording_epoch(evict_epoch);
    // Now submit ticket 1 after rebind (before reap runs).
    queue.record_submitted(1);
    let epoch_c = timeline.current_epoch();
    let tickets_c = timeline.snapshot_tickets();
    assert!(!cache.finish_refreshed_view(
        &*host,
        descriptors,
        tex_c.texture_id,
        v_old_c,
        v_new_c,
        2,
        true,
        epoch_c,
        tickets_c,
    ));
    // Must NOT destroy while post-rebind ticket 1 is still pending!
    assert_eq!(cache.reap_completed(&*host), 0);
    assert!(!raw.destroyed_textures().contains(&tex_c.texture_id));
    assert!(!raw.destroyed_views().contains(&v_new_c));
    // Once ticket 1 completes, reap scrubs `v_new_c` and destroys both.
    host.signal_fence(fence, 1).expect("signal 1");
    assert_eq!(cache.reap_completed(&*host), 1);
    assert!(raw.destroyed_textures().contains(&tex_c.texture_id));
    assert!(raw.destroyed_views().contains(&v_new_c));
    assert_eq!(
        heap.slots.read().unwrap_or_else(|p| p.into_inner())[1],
        null_slot
    );
}

#[test]
fn resource_srv_and_uav_dedup_and_keep_shared_view_on_write_failure() {
    use crate::device::descriptors::{
        dev_create_shader_resource_view, dev_create_unordered_access_view,
    };
    use crate::resource::{ResourceHandle, new_resource_with_reaper};
    use crate::types::{
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_SHADER_RESOURCE_VIEW_DESC,
        D3D12_UAV_DIMENSION_TEXTURE2D, D3D12_UNORDERED_ACCESS_VIEW_DESC,
        DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
    };

    let raw = Arc::new(DestroyTrackingHost::new());
    let host: Arc<dyn HostGpu> = Arc::clone(&raw) as Arc<dyn HostGpu>;
    let dev = make_xbox_test_device(Arc::clone(&host));
    let dev_ptr = dev.as_void_ptr();
    let (heap, _) = test_cbv_srv_uav_heap(&dev, &host, 8);
    let reaper = &dev.state.deferred_texture_reaper;

    let mut rd = make_2d_mip_texture_desc(64, 64, 4);
    rd.flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    let tex_desc = TextureDesc::texture_2d(
        64,
        64,
        Format::R8G8B8A8Unorm,
        TextureUsage {
            sampled: true,
            unordered_access: true,
            ..TextureUsage::NONE
        },
    )
    .with_mips(4);
    let tex_id = host.create_texture(&tex_desc).expect("texture");
    let res = new_resource_with_reaper(
        Arc::clone(&host),
        ResourceHandle::Texture {
            id: tex_id,
            format: Format::R8G8B8A8Unorm,
        },
        rd,
        crate::types::D3D12_HEAP_PROPERTIES::default(),
        0,
        gantry_host_api::resource::MemoryClass::Device,
        0,
        &dev.state.upload_tracker,
        Arc::clone(reaper),
    );
    let res_ptr = res.as_void_ptr();
    let slot_handle = |idx: usize| D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: heap.cpu_base() + idx * DESCRIPTOR_HANDLE_INCREMENT,
    };

    let srv_mip0 = D3D12_SHADER_RESOURCE_VIEW_DESC {
        format: DXGI_FORMAT_R8G8B8A8_UNORM,
        view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        shader_4_component_mapping: 0x1688,
        first_element_or_mip: (4u64 << 32) | 0,
        num_elements_or_mips: 0,
        structure_byte_stride: 0,
    };
    let srv_mip1 = D3D12_SHADER_RESOURCE_VIEW_DESC {
        first_element_or_mip: (3u64 << 32) | 1,
        ..srv_mip0
    };
    let srv_srgb = D3D12_SHADER_RESOURCE_VIEW_DESC {
        format: DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
        ..srv_mip0
    };
    let uav_mip0 = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        format: DXGI_FORMAT_R8G8B8A8_UNORM,
        view_dimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        first_element_or_mip: 0,
        num_elements_or_plane: 0,
        structure_byte_stride: 0,
    };
    let uav_mip1 = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        first_element_or_mip: 1,
        ..uav_mip0
    };

    let before_calls = raw.create_view_calls();
    // SAFETY: Valid device/resource/heap pointers and local stack descriptors.
    unsafe {
        dev_create_shader_resource_view(dev_ptr, res_ptr, &srv_mip0, slot_handle(0));
        dev_create_shader_resource_view(dev_ptr, res_ptr, &srv_mip0, slot_handle(1));
        dev_create_shader_resource_view(dev_ptr, res_ptr, &srv_mip1, slot_handle(2));
        dev_create_shader_resource_view(dev_ptr, res_ptr, &srv_srgb, slot_handle(3));
        dev_create_unordered_access_view(
            dev_ptr,
            res_ptr,
            std::ptr::null_mut(),
            &uav_mip0,
            slot_handle(4),
        );
        dev_create_unordered_access_view(
            dev_ptr,
            res_ptr,
            std::ptr::null_mut(),
            &uav_mip0,
            slot_handle(5),
        );
        dev_create_unordered_access_view(
            dev_ptr,
            res_ptr,
            std::ptr::null_mut(),
            &uav_mip1,
            slot_handle(6),
        );
    }
    // 5 distinct views: srv_mip0, srv_mip1, srv_srgb, uav_mip0, uav_mip1.
    assert_eq!(raw.create_view_calls() - before_calls, 5);
    assert_eq!(reaper.child_view_count(), 5);
    let srv_v0 = {
        let slots = heap.slots.read().unwrap_or_else(|p| p.into_inner());
        let CpuDescriptorSlot::Shader(Descriptor::Texture(srv0)) = slots[0] else {
            panic!("expected texture SRV in slot 0");
        };
        assert_eq!(
            slots[1],
            CpuDescriptorSlot::Shader(Descriptor::Texture(srv0))
        );
        assert_ne!(
            slots[2],
            CpuDescriptorSlot::Shader(Descriptor::Texture(srv0))
        );
        assert_ne!(
            slots[3],
            CpuDescriptorSlot::Shader(Descriptor::Texture(srv0))
        );
        let CpuDescriptorSlot::Shader(Descriptor::StorageTexture(uav0)) = slots[4] else {
            panic!("expected texture UAV in slot 4");
        };
        assert_eq!(
            slots[5],
            CpuDescriptorSlot::Shader(Descriptor::StorageTexture(uav0))
        );
        assert_ne!(
            slots[6],
            CpuDescriptorSlot::Shader(Descriptor::StorageTexture(uav0))
        );
        assert_ne!(srv0, uav0);
        srv0
    };

    // Failing descriptor write on slot 7 against the already-cached `srv_v0` must NOT destroy it.
    raw.set_write_filter(Some(Box::new(|first, descs| {
        !(first <= 7 && first + (descs.len() as u32) > 7)
    })));
    // SAFETY: Valid device/resource/heap pointers and local stack descriptor.
    unsafe {
        dev_create_shader_resource_view(dev_ptr, res_ptr, &srv_mip0, slot_handle(7));
    }
    raw.set_write_filter(None);
    assert_eq!(raw.create_view_calls() - before_calls, 5);
    assert_eq!(reaper.child_view_count(), 5);
    assert!(!raw.destroyed_views().contains(&srv_v0));

    // Dropping the resource and draining the reaper clears all cached views and keys.
    drop(res);
    assert_eq!(reaper.drain_live(&*host), 1);
    assert_eq!(reaper.child_view_count(), 0);
}

#[test]
fn inline_srv_and_uav_dedup_reuses_refreshed_view_and_clears_on_eviction() {
    use crate::device::xbox_slots::dev_xbox_create_unordered_access_view_x;
    use crate::types::{
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_UAV_DIMENSION_TEXTURE2D,
        D3D12_UNORDERED_ACCESS_VIEW_DESC_X,
    };

    let raw = Arc::new(DestroyTrackingHost::new());
    let host: Arc<dyn HostGpu> = Arc::clone(&raw) as Arc<dyn HostGpu>;
    let dev = make_xbox_test_device(Arc::clone(&host));
    let dev_ptr = dev.as_void_ptr();
    let cache = &dev.state.xbox_inline_textures;
    let descriptors = &dev.state.descriptors;
    let (heap, _) = test_cbv_srv_uav_heap(&dev, &host, 8);
    let slot_handle = |idx: usize| D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: heap.cpu_base() + idx * DESCRIPTOR_HANDLE_INCREMENT,
    };

    let mut rd = make_2d_mip_texture_desc(128, 128, 4);
    rd.flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    let (entry, _, _) =
        resolve_or_create_xbox_texture(&dev.state, &rd, 0x90_0000, DXGI_FORMAT_UNKNOWN, true)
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
        gpu_virtual_address: 0x90_0000,
        metadata: 0,
        reserved: [0; 3],
    };
    let uav_desc = D3D12_UNORDERED_ACCESS_VIEW_DESC_X {
        format: DXGI_FORMAT_R8G8B8A8_UNORM,
        view_dimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        first_element_or_mip: 0,
        num_elements_or_plane: 0,
        structure_byte_stride: 0,
        counter_offset_in_bytes: 0,
        flags: 0,
        _pad1: 0,
        gpu_virtual_address: 0x90_0000,
        counter_gpu_virtual_address: 0,
        reserved: [0; 2],
    };

    let calls_before = raw.create_view_calls();
    let mut trace = XboxCreateSrvXTrace {
        desc: None,
        status: "",
        inline_meta: None,
    };
    // SAFETY: Valid device pointer, local stack descriptors, and live heap handles.
    unsafe {
        assert_eq!(
            xbox_create_shader_resource_view_x_inner(
                dev_ptr,
                &rd,
                &srv_desc,
                slot_handle(0),
                &mut trace,
            ),
            S_OK
        );
        assert_eq!(
            xbox_create_shader_resource_view_x_inner(
                dev_ptr,
                &rd,
                &srv_desc,
                slot_handle(1),
                &mut trace,
            ),
            S_OK
        );
        dev_xbox_create_unordered_access_view_x(
            dev_ptr,
            (&rd as *const D3D12_RESOURCE_DESC).cast_mut().cast(),
            (&uav_desc as *const D3D12_UNORDERED_ACCESS_VIEW_DESC_X)
                .cast_mut()
                .cast(),
            slot_handle(2),
        );
        dev_xbox_create_unordered_access_view_x(
            dev_ptr,
            (&rd as *const D3D12_RESOURCE_DESC).cast_mut().cast(),
            (&uav_desc as *const D3D12_UNORDERED_ACCESS_VIEW_DESC_X)
                .cast_mut()
                .cast(),
            slot_handle(3),
        );
    }
    // Exactly 1 SRV view + 1 UAV view created (distinct because `is_uav` differs).
    assert_eq!(raw.create_view_calls() - calls_before, 2);
    assert_eq!(cache.live_view_count_for_texture(entry.texture_id), 2);
    assert_eq!(
        cache.tracked_srv_views_for_texture(entry.texture_id).len(),
        1
    );
    let (v0_srv, v0_uav) = {
        let slots = heap.slots.read().unwrap_or_else(|p| p.into_inner());
        let CpuDescriptorSlot::Shader(Descriptor::Texture(s0)) = slots[0] else {
            panic!("expected SRV");
        };
        assert_eq!(slots[1], CpuDescriptorSlot::Shader(Descriptor::Texture(s0)));
        let CpuDescriptorSlot::Shader(Descriptor::StorageTexture(u0)) = slots[2] else {
            panic!("expected UAV");
        };
        assert_eq!(
            slots[3],
            CpuDescriptorSlot::Shader(Descriptor::StorageTexture(u0))
        );
        assert_ne!(s0, u0);
        (s0, u0)
    };

    // Refresh the tracked SRV from mip 0 -> mip 2.
    let refreshed = cache.refresh_srv_views_for_texture(
        &*host,
        descriptors,
        entry.texture_id,
        |base, count| effective_resident_mip_range(base, count, |m| m >= 2),
    );
    assert_eq!(refreshed, 1);
    let v2_srv = cache.tracked_srv_views_for_texture(entry.texture_id)[0].view_id;
    assert_ne!(v2_srv, v0_srv);
    assert!(!descriptors.is_texture_view_retired(v0_uav));

    // Repeated identical CreateShaderResourceViewX MUST return `v2_srv` with ZERO new host create
    // and ZERO duplicate tracked row.
    let calls_before_repeat = raw.create_view_calls();
    // SAFETY: Valid device pointer, local stack descriptors, and live heap handle.
    unsafe {
        assert_eq!(
            xbox_create_shader_resource_view_x_inner(
                dev_ptr,
                &rd,
                &srv_desc,
                slot_handle(4),
                &mut trace,
            ),
            S_OK
        );
    }
    assert_eq!(raw.create_view_calls(), calls_before_repeat);
    assert_eq!(
        cache.tracked_srv_views_for_texture(entry.texture_id).len(),
        1
    );
    assert_eq!(cache.live_view_count_for_texture(entry.texture_id), 2);
    assert_eq!(
        heap.slots.read().unwrap_or_else(|p| p.into_inner())[4],
        CpuDescriptorSlot::Shader(Descriptor::Texture(v2_srv))
    );

    // LRU eviction clears the entry and its keys so re-creation starts fresh.
    cache.set_limits(0, 1);
    let _ = resolve_or_create_xbox_texture(&dev.state, &rd, 0x91_0000, DXGI_FORMAT_UNKNOWN, true)
        .expect("evicting texture");
    assert_eq!(cache.live_view_count_for_texture(entry.texture_id), 0);
    assert!(
        cache
            .tracked_srv_views_for_texture(entry.texture_id)
            .is_empty()
    );
}

#[test]
fn concurrent_same_key_view_creation_destroys_loser_and_preserves_counts() {
    use crate::device::descriptors::{acquire_inline_texture_view, acquire_resource_child_view};
    use crate::resource::TextureViewCacheKey;

    let raw = Arc::new(DestroyTrackingHost::new());
    let host: Arc<dyn HostGpu> = Arc::clone(&raw) as Arc<dyn HostGpu>;
    let dev = make_xbox_test_device(Arc::clone(&host));
    let rd = make_2d_mip_texture_desc(64, 64, 4);

    // 1. Resource child view race.
    let tex_res = host
        .create_texture(&TextureDesc::texture_2d(
            64,
            64,
            Format::R8G8B8A8Unorm,
            TextureUsage {
                sampled: true,
                ..TextureUsage::NONE
            },
        ))
        .expect("resource texture");
    let res_view_desc = TextureViewDesc::level_zero(tex_res, Format::R8G8B8A8Unorm);
    let res_key = TextureViewCacheKey::from_desc(&res_view_desc, false);
    let winner_res = host.create_texture_view(&res_view_desc).expect("winner");
    let reaper = Arc::clone(&dev.state.deferred_texture_reaper);
    raw.set_create_view_hook(Box::new(move |_| {
        let _ = reaper.register_or_get_child_view(tex_res, res_key, winner_res);
    }));
    let (returned_res, tracked) =
        acquire_resource_child_view(&dev.state, &res_view_desc, false, false).expect("acquire");
    assert!(tracked);
    assert_eq!(returned_res, winner_res);
    assert_eq!(dev.state.deferred_texture_reaper.child_view_count(), 1);
    let destroyed = raw.destroyed_views();
    assert_eq!(destroyed.len(), 1);
    assert_ne!(destroyed[0], winner_res);

    // 2. Inline texture view race.
    let (inline_entry, _, _) =
        resolve_or_create_xbox_texture(&dev.state, &rd, 0x92_0000, DXGI_FORMAT_UNKNOWN, false)
            .expect("inline texture");
    let inline_view_desc =
        TextureViewDesc::level_zero(inline_entry.texture_id, Format::R8G8B8A8Unorm);
    let inline_key = TextureViewCacheKey::from_desc(&inline_view_desc, false);
    let winner_inline = host
        .create_texture_view(&inline_view_desc)
        .expect("winner inline");
    let cache = &dev.state.xbox_inline_textures;
    let tex_id = inline_entry.texture_id;
    let destroyed_before = raw.destroyed_views().len();
    std::thread::scope(|scope| {
        let (tx_in, rx_in) = std::sync::mpsc::channel();
        let (tx_out, rx_out) = std::sync::mpsc::channel();
        raw.set_create_view_hook(Box::new(move |_| {
            tx_in.send(()).unwrap();
            rx_out.recv().unwrap();
        }));
        let handle = scope.spawn(move || {
            rx_in.recv().unwrap();
            let _ = cache.register_or_get_view(tex_id, inline_key, winner_inline, None);
            tx_out.send(()).unwrap();
        });
        let returned_inline =
            acquire_inline_texture_view(&dev.state, &inline_view_desc, false, false)
                .expect("acquire inline");
        handle.join().unwrap();
        assert_eq!(returned_inline, winner_inline);
        assert_eq!(cache.live_view_count_for_texture(tex_id), 1);
        let destroyed = raw.destroyed_views();
        assert_eq!(destroyed.len(), destroyed_before + 1);
        assert_ne!(destroyed[destroyed_before], winner_inline);
    });
}

#[test]
fn inline_srv_dedup_waits_for_active_refresh_without_returning_retired_view() {
    use crate::resource::TextureViewCacheKey;

    let raw = Arc::new(DestroyTrackingHost::new());
    let host: Arc<dyn HostGpu> = Arc::clone(&raw) as Arc<dyn HostGpu>;
    let dev = make_xbox_test_device(Arc::clone(&host));
    let cache = &dev.state.xbox_inline_textures;
    let descriptors = &dev.state.descriptors;
    let (heap, _) = test_cbv_srv_uav_heap(&dev, &host, 4);
    let rd = make_2d_mip_texture_desc(128, 128, 4);
    let (entry, _, _) =
        resolve_or_create_xbox_texture(&dev.state, &rd, 0x93_0000, DXGI_FORMAT_UNKNOWN, false)
            .expect("inline texture");
    let (v0, req_desc) = create_mip_view(&*host, entry.texture_id, 0, 4);
    let req_key = TextureViewCacheKey::from_desc(&req_desc, false);
    assert!(write_shader_descriptor(
        &dev.state,
        &heap,
        0,
        Descriptor::Texture(v0)
    ));
    cache.register_srv_view(entry.texture_id, v0, req_desc, 0);

    // Pause `refresh_srv_views_for_texture` right after `rebind_texture_view_and_retire` has
    // retired `v0` (while `refresh_lock` is held and `refreshing_texture == Some(tex_id)`), and
    // verify `find_cached_view` waits and returns `v1` instead of the retired `v0`.
    let (tx_retired, rx_retired) = std::sync::mpsc::channel();
    let (tx_finish, rx_finish) = std::sync::mpsc::channel();
    raw.set_write_hook(Box::new(move |_, _| {
        let _ = tx_retired.send(());
        let _ = rx_finish.recv();
    }));

    std::thread::scope(|scope| {
        let refresh_thread = scope.spawn(|| {
            cache.refresh_srv_views_for_texture(
                &*host,
                descriptors,
                entry.texture_id,
                |base, count| effective_resident_mip_range(base, count, |m| m >= 2),
            )
        });
        rx_retired.recv().expect("entered rebind write");
        let (tx_lookup, rx_lookup) = std::sync::mpsc::channel();
        let lookup_thread = scope.spawn(move || {
            let found = cache.find_cached_view(entry.texture_id, &req_key);
            tx_lookup.send(found).unwrap();
        });
        // While refresh is paused, lookup must block rather than returning retired `v0`.
        assert!(
            rx_lookup
                .recv_timeout(std::time::Duration::from_millis(50))
                .is_err()
        );
        tx_finish.send(()).unwrap();
        assert_eq!(refresh_thread.join().unwrap(), 1);
        lookup_thread.join().unwrap();
        let v1 = cache.tracked_srv_views_for_texture(entry.texture_id)[0].view_id;
        assert_ne!(v1, v0);
        assert_eq!(rx_lookup.recv().unwrap(), Some(v1));
    });
}
