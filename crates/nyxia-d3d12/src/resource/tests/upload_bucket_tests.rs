use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use nyxia_os::test_wait::{BoundedBarrier, BoundedGate};

use super::*;
use crate::com::S_OK;
use crate::exports::{GuestAllocationOutcome, GuestMemoryPin, GuestResourceAllocator};
use crate::types::{
    D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_TEXTURE_LAYOUT_UNKNOWN,
    D3D12_TEXTURE_LAYOUT_XBOX_LINEAR, D3D12_TEXTURE_LAYOUT_XBOX_SW_4KB_S,
    DXGI_FORMAT_R8G8B8A8_UNORM,
};

struct NoopPin;
impl GuestMemoryPin for NoopPin {}

struct NoopGuestAllocator;
impl GuestResourceAllocator for NoopGuestAllocator {
    fn allocate(&self, _size: usize, _attributes: u64) -> GuestAllocationOutcome {
        GuestAllocationOutcome::Skipped
    }
    fn free(&self, _address: usize, _attributes: u64) {}
}

fn make_inline_backing_with_query(
    host: &Arc<dyn HostGpu>,
    tracker: &UploadTracker,
    guest_base: usize,
    rd: D3D12_RESOURCE_DESC,
    layout: XboxTextureLayout,
    query: VirtualAllocationQueryCallback,
) -> Arc<XboxTextureGuestBacking> {
    let tex_id = host
        .create_texture(
            &TextureDesc::texture_2d(
                rd.width as u32,
                rd.height,
                Format::R8G8B8A8Unorm,
                TextureUsage {
                    sampled: true,
                    copy_dest: true,
                    ..TextureUsage::NONE
                },
            )
            .with_mips(layout.mip_levels)
            .starting_in(GpuResourceState::ShaderResource),
        )
        .unwrap();
    Arc::new(XboxTextureGuestBacking::new_with_reaper(
        guest_base,
        layout,
        query,
        rd.format,
        Format::R8G8B8A8Unorm,
        tex_id,
        GpuResourceState::ShaderResource,
        Arc::clone(tracker.staging_reaper()),
    ))
}

fn make_placed_tex_with_reaper(
    host: &Arc<dyn HostGpu>,
    tracker: &UploadTracker,
    guest: &[u8],
    rd: D3D12_RESOURCE_DESC,
    query: VirtualAllocationQueryCallback,
) -> (
    ComPtr<ID3D12Resource>,
    Arc<XboxTextureGuestBacking>,
    TextureId,
) {
    let layout = compute_xbox_texture_layout(&rd).expect("valid xbox texture layout");
    let tex_id = host
        .create_texture(
            &TextureDesc::texture_2d(
                rd.width as u32,
                rd.height,
                Format::R8G8B8A8Unorm,
                TextureUsage {
                    sampled: true,
                    copy_dest: true,
                    ..TextureUsage::NONE
                },
            )
            .with_mips(layout.mip_levels)
            .starting_in(GpuResourceState::ShaderResource),
        )
        .unwrap();
    let backing = Arc::new(XboxTextureGuestBacking::new_with_reaper(
        guest.as_ptr() as usize,
        layout,
        query,
        rd.format,
        Format::R8G8B8A8Unorm,
        tex_id,
        GpuResourceState::ShaderResource,
        Arc::clone(tracker.staging_reaper()),
    ));
    let res = new_resource_with_xbox_texture_backing(
        Arc::clone(host),
        ResourceHandle::Texture {
            id: tex_id,
            format: Format::R8G8B8A8Unorm,
        },
        rd,
        D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
        D3D12_HEAP_FLAG_NONE,
        MemoryClass::Device,
        guest.as_ptr() as u64,
        tracker,
        Arc::clone(&backing),
        Box::new(|| {}),
    );
    (res, backing, tex_id)
}

#[test]
fn bucket_transitions_ordering_and_visibility_for_placed_and_inline_textures() {
    let state = Arc::new(Mutex::new(RecordingState::default()));
    let host: Arc<dyn HostGpu> = RecordingHost::with_shared_state(Arc::clone(&state));
    let tracker = UploadTracker::with_host_and_dirty_page_tracker(&host, None);

    let rd_tiled = make_tex_desc(
        32,
        32,
        1,
        1,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_TEXTURE_LAYOUT_XBOX_SW_4KB_S,
    );
    let rd_lin = make_tex_desc(
        4,
        2,
        1,
        1,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_TEXTURE_LAYOUT_XBOX_LINEAR,
    );
    let rd_unknown = make_tex_desc(
        4,
        2,
        1,
        1,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_TEXTURE_LAYOUT_UNKNOWN,
    );
    let tiled_layout = compute_xbox_texture_layout(&rd_tiled).unwrap();
    let lin_layout = compute_xbox_texture_layout(&rd_lin).unwrap();

    // 1. Dormant -> HotTextures -> ColdTextures -> HotTextures (static placed tiled texture).
    let mut tiled_guest = vec![0u8; tiled_layout.total_size];
    let q_tiled = readable_query_for(tiled_guest.as_ptr() as usize, tiled_guest.len());
    let (tiled_res, tiled_backing, tiled_id) =
        make_placed_tex_with_reaper(&host, &tracker, &tiled_guest, rd_tiled, q_tiled);
    assert_eq!(tracker.bucket_counts().dormant, 1);
    assert_eq!(tracker.bucket_counts().hot_textures, 0);
    tracker.flush_all_mapped().unwrap();
    assert_eq!(tracker.last_walk_stats().total_visited(), 0);
    assert!(state.lock().unwrap().captured_copies.is_empty());

    // Map -> write -> submit: wakes from Dormant to HotTextures and uploads immediately.
    let mut ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(tiled_res.state.inner.map(0, &mut ptr), S_OK);
    tiled_guest[0..4].copy_from_slice(&[0x11, 0x22, 0x33, 0x44]);
    tracker.flush_all_mapped().unwrap();
    assert_eq!(tracker.bucket_counts().hot_textures, 1);
    assert_eq!(tracker.bucket_counts().dormant, 0);
    assert_eq!(tracker.last_walk_stats().hot_textures_visited, 1);
    assert!(
        state
            .lock()
            .unwrap()
            .captured_copies
            .iter()
            .any(|(c, _)| c.texture.texture == tiled_id)
    );

    // Unmap({0, 0}) keeps ever_mapped texture hot across DYNAMIC_XBOX_TEXTURE_COLD_STREAK_THRESHOLD,
    // then demotes HotTextures -> ColdTextures.
    tiled_res
        .state
        .inner
        .unmap(0, Some(D3D12_RANGE { begin: 0, end: 0 }));
    for _ in 0..DYNAMIC_XBOX_TEXTURE_COLD_STREAK_THRESHOLD {
        tracker.flush_all_mapped().unwrap();
    }
    assert_eq!(tracker.bucket_counts().cold_textures, 1);
    assert_eq!(tracker.bucket_counts().hot_textures, 0);

    // Write while cold -> next submit catches it on cold turn and promotes back to HotTextures.
    state.lock().unwrap().captured_copies.clear();
    tiled_guest[0..4].copy_from_slice(&[0x55, 0x66, 0x77, 0x88]);
    tracker.flush_all_mapped().unwrap();
    assert_eq!(tracker.last_walk_stats().cold_textures_visited, 1);
    assert_eq!(tracker.bucket_counts().hot_textures, 1);
    assert_eq!(tracker.bucket_counts().cold_textures, 0);
    assert!(
        state
            .lock()
            .unwrap()
            .captured_copies
            .iter()
            .any(|(c, _)| c.texture.texture == tiled_id)
    );
    drop(tiled_res);
    drop(tiled_backing);
    tracker.flush_all_mapped().unwrap();
    assert_eq!(tracker.bucket_counts().total(), 0);

    // 2. GPU-writable placed texture: Dormant -> HotTextures on Map -> Dormant on Unmap.
    let mut rt_rd = rd_lin;
    rt_rd.flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
    let mut rt_guest = vec![0u8; lin_layout.total_size];
    let q_rt = readable_query_for(rt_guest.as_ptr() as usize, rt_guest.len());
    let (rt_res, _rt_backing, rt_id) =
        make_placed_tex_with_reaper(&host, &tracker, &rt_guest, rt_rd, q_rt);
    assert_eq!(tracker.bucket_counts().dormant, 1);
    tracker.flush_all_mapped().unwrap();
    assert_eq!(tracker.last_walk_stats().total_visited(), 0);

    assert_eq!(rt_res.state.inner.map(0, &mut ptr), S_OK);
    rt_guest[0..4].copy_from_slice(&[0xAA, 0xBB, 0xCC, 0xDD]);
    state.lock().unwrap().captured_copies.clear();
    tracker.flush_all_mapped().unwrap();
    assert_eq!(tracker.bucket_counts().hot_textures, 1);
    assert_eq!(tracker.bucket_counts().dormant, 0);
    assert!(
        state
            .lock()
            .unwrap()
            .captured_copies
            .iter()
            .any(|(c, _)| c.texture.texture == rt_id)
    );

    rt_res
        .state
        .inner
        .unmap(0, Some(D3D12_RANGE { begin: 0, end: 0 }));
    tracker.flush_all_mapped().unwrap();
    assert_eq!(tracker.bucket_counts().dormant, 1);
    assert_eq!(tracker.bucket_counts().hot_textures, 0);
    assert_eq!(tracker.last_walk_stats().total_visited(), 0);
    drop(rt_res);
    tracker.flush_all_mapped().unwrap();

    // 3. UNKNOWN-layout never-mapped placed texture: Dormant -> HotTextures on first Map.
    let mut unk_guest = vec![0u8; lin_layout.total_size];
    let q_unk = readable_query_for(unk_guest.as_ptr() as usize, unk_guest.len());
    let (unk_res, _unk_backing, unk_id) =
        make_placed_tex_with_reaper(&host, &tracker, &unk_guest, rd_unknown, q_unk);
    assert_eq!(tracker.bucket_counts().dormant, 1);
    tracker.flush_all_mapped().unwrap();
    assert_eq!(tracker.last_walk_stats().total_visited(), 0);

    assert_eq!(unk_res.state.inner.map(0, &mut ptr), S_OK);
    unk_guest[0..4].copy_from_slice(&[0x12, 0x34, 0x56, 0x78]);
    state.lock().unwrap().captured_copies.clear();
    tracker.flush_all_mapped().unwrap();
    assert_eq!(tracker.bucket_counts().hot_textures, 1);
    assert!(
        state
            .lock()
            .unwrap()
            .captured_copies
            .iter()
            .any(|(c, _)| c.texture.texture == unk_id)
    );
    drop(unk_res);
    tracker.flush_all_mapped().unwrap();

    // 4. Dormant -> PendingHot -> PendingCold -> Dormant (placed) AND PendingCold -> HotTextures via Map.
    let mut p_guest1 = vec![0u8; tiled_layout.total_size];
    let q_p1 = readable_query_for(p_guest1.as_ptr() as usize, p_guest1.len());
    let (p_res1, p_backing1, p_id1) =
        make_placed_tex_with_reaper(&host, &tracker, &p_guest1, rd_tiled, q_p1);
    assert_eq!(tracker.bucket_counts().dormant, 1);
    assert_eq!(
        p_backing1.upload_initial_or_mark_pending(&host, true, true),
        0
    );
    for _ in 0..LINEAR_COLD_STREAK_THRESHOLD {
        tracker.flush_all_mapped().unwrap();
    }
    assert_eq!(tracker.bucket_counts().pending_cold, 1);
    assert_eq!(tracker.bucket_counts().pending_hot, 0);

    // Populate p_guest1 while in PendingCold -> uploads and moves to Dormant.
    p_guest1[0..4].copy_from_slice(&[0xFE, 0xED, 0xFA, 0xCE]);
    state.lock().unwrap().captured_copies.clear();
    tracker.flush_all_mapped().unwrap();
    assert!(!p_backing1.has_pending_unpopulated());
    assert_eq!(tracker.bucket_counts().pending_cold, 0);
    assert_eq!(tracker.bucket_counts().dormant, 1);
    assert!(
        state
            .lock()
            .unwrap()
            .captured_copies
            .iter()
            .any(|(c, _)| c.texture.texture == p_id1)
    );
    drop(p_res1);
    drop(p_backing1);
    tracker.flush_all_mapped().unwrap();

    // 4b. PendingCold -> HotTextures via Map() (bypasses saturated PendingCold RR immediately).
    let sat_guests: Vec<Vec<u8>> = (0..32)
        .map(|_| vec![0u8; tiled_layout.total_size])
        .collect();
    let sat_res: Vec<_> = sat_guests
        .iter()
        .map(|g| {
            let (res, b, _) = make_placed_tex_with_reaper(
                &host,
                &tracker,
                g,
                rd_tiled,
                readable_query_for(g.as_ptr() as usize, g.len()),
            );
            assert_eq!(b.upload_initial_or_mark_pending(&host, true, true), 0);
            res
        })
        .collect();
    let mut p_guest2 = vec![0u8; tiled_layout.total_size];
    let q_p2 = readable_query_for(p_guest2.as_ptr() as usize, p_guest2.len());
    let (p_res2, p_backing2, p_id2) =
        make_placed_tex_with_reaper(&host, &tracker, &p_guest2, rd_tiled, q_p2);
    assert_eq!(
        p_backing2.upload_initial_or_mark_pending(&host, true, true),
        0
    );
    for _ in 0..LINEAR_COLD_STREAK_THRESHOLD {
        tracker.flush_all_mapped().unwrap();
    }
    assert_eq!(tracker.bucket_counts().pending_cold, 33);
    // p_res2 is last in PendingCold (index 32 > 16 budget). Map() wakes it directly into
    // HotTextures so its write uploads on the very next submit without waiting for cold RR.
    assert_eq!(p_res2.state.inner.map(0, &mut ptr), S_OK);
    p_guest2[0..4].copy_from_slice(&[0x42, 0x43, 0x44, 0x45]);
    state.lock().unwrap().captured_copies.clear();
    tracker.flush_all_mapped().unwrap();
    assert_eq!(tracker.bucket_counts().hot_textures, 1);
    assert_eq!(tracker.bucket_counts().pending_cold, 32);
    assert!(
        state
            .lock()
            .unwrap()
            .captured_copies
            .iter()
            .any(|(c, _)| c.texture.texture == p_id2)
    );
    drop((p_res2, p_backing2, sat_res));
    let _ = &sat_guests;
    tracker.flush_all_mapped().unwrap();
    assert_eq!(tracker.bucket_counts().total(), 0);

    // 5. Uncommitted inline pending tiled texture demotes PendingHot -> PendingCold via
    //    record_clean_scan, then uploads and removes itself once memory commits and fills.
    let mut uncomm_guest = vec![0u8; tiled_layout.total_size];
    let uncomm_readable = Arc::new(AtomicBool::new(false));
    let uncomm_q = make_guest_va_sync_query(
        uncomm_guest.as_ptr() as usize,
        uncomm_guest.len(),
        Arc::clone(&uncomm_readable),
    );
    let uncomm_backing = make_inline_backing_with_query(
        &host,
        &tracker,
        uncomm_guest.as_ptr() as usize,
        rd_tiled,
        tiled_layout.clone(),
        uncomm_q,
    );
    assert_eq!(
        uncomm_backing.upload_initial_or_mark_pending(&host, true, true),
        0
    );
    assert!(uncomm_backing.has_pending_unpopulated());
    tracker.register_inline_xbox_texture(&host, &uncomm_backing);
    assert_eq!(tracker.bucket_counts().pending_hot, 1);
    assert_eq!(tracker.inline_host_override_count(), 0);

    for expected in 1..=LINEAR_COLD_STREAK_THRESHOLD {
        tracker.flush_all_mapped().unwrap();
        assert_eq!(uncomm_backing.clean_submit_streak(), expected);
    }
    assert_eq!(tracker.bucket_counts().pending_hot, 0);
    assert_eq!(tracker.bucket_counts().pending_cold, 1);

    // Commit memory and populate non-zero bytes: next submit uploads and removes inline entry.
    uncomm_guest[0..4].copy_from_slice(&[0x90, 0x80, 0x70, 0x60]);
    uncomm_readable.store(true, Ordering::Release);
    state.lock().unwrap().captured_copies.clear();
    tracker.flush_all_mapped().unwrap();
    assert!(!uncomm_backing.has_pending_unpopulated());
    assert_eq!(tracker.bucket_counts().total(), 0);
    assert_eq!(tracker.tracked_inline_count(), 0);
    assert!(
        state
            .lock()
            .unwrap()
            .captured_copies
            .iter()
            .any(|(c, _)| c.texture.texture == uncomm_backing.tex_id)
    );

    // 6. ColdTextures -> HotTextures via `upload_on_reference` (inline linear texture behind
    //    32 other cold linear textures).
    let filler_guests: Vec<Vec<u8>> = (0..32).map(|_| vec![0u8; lin_layout.total_size]).collect();
    let filler_backings: Vec<_> = filler_guests
        .iter()
        .map(|g| {
            let b = make_inline_backing_with_query(
                &host,
                &tracker,
                g.as_ptr() as usize,
                rd_lin,
                lin_layout.clone(),
                readable_query_for(g.as_ptr() as usize, g.len()),
            );
            tracker.register_inline_xbox_texture(&host, &b);
            b
        })
        .collect();
    let mut ref_guest = vec![0x11u8; lin_layout.total_size];
    let ref_backing = make_inline_backing_with_query(
        &host,
        &tracker,
        ref_guest.as_ptr() as usize,
        rd_lin,
        lin_layout.clone(),
        readable_query_for(ref_guest.as_ptr() as usize, ref_guest.len()),
    );
    // Complete an initial upload so `upload_count == 1` (`awaits_content() == false`, still static).
    assert!(ref_backing.upload_dirty_subresources(&host).unwrap() > 0);
    tracker.register_inline_xbox_texture(&host, &ref_backing);
    for _ in 0..LINEAR_COLD_STREAK_THRESHOLD {
        tracker.flush_all_mapped().unwrap();
    }
    assert_eq!(tracker.bucket_counts().cold_textures, 33);
    assert_eq!(tracker.bucket_counts().hot_textures, 0);

    // Write + descriptor reference uploads at the next submission and promotes back to
    // HotTextures.
    ref_guest[0..4].copy_from_slice(&[0xDE, 0xAD, 0xC0, 0xDE]);
    assert!(tracker.upload_on_reference(&host, &ref_backing) > 0);
    tracker.flush_all_mapped().unwrap();
    assert_eq!(tracker.bucket_counts().hot_textures, 1);
    assert_eq!(tracker.bucket_counts().cold_textures, 32);

    // Subsequent direct write flushes immediately on the very next submit (hot, no cold wait).
    ref_guest[0..4].copy_from_slice(&[0xBA, 0xAD, 0xF0, 0x0D]);
    state.lock().unwrap().captured_copies.clear();
    tracker.flush_all_mapped().unwrap();
    assert_eq!(tracker.last_walk_stats().hot_textures_visited, 1);
    assert!(
        state
            .lock()
            .unwrap()
            .captured_copies
            .iter()
            .any(|(c, _)| c.texture.texture == ref_backing.tex_id)
    );
    drop(filler_backings);
    let _ = &filler_guests;
}

#[test]
fn pending_count_limits_apply_even_with_large_byte_budget() {
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let tracker = UploadTracker::with_host_and_dirty_page_tracker(&host, None);
    // Huge byte budget so only the count caps can bound how many small textures are scanned.
    tracker.set_pending_budget_bytes(512 * 1024 * 1024);

    let rd_tiled = make_tex_desc(
        32,
        32,
        1,
        1,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_TEXTURE_LAYOUT_XBOX_SW_4KB_S,
    );
    let tiled_layout = compute_xbox_texture_layout(&rd_tiled).unwrap();
    let total = MAX_PENDING_TILED_SCANS_PER_SUBMIT + 40;
    let mut guests: Vec<Vec<u8>> = (0..total)
        .map(|_| vec![0u8; tiled_layout.total_size])
        .collect();
    let mut backings = Vec::with_capacity(total);
    for g in &guests {
        let b = make_inline_backing_with_query(
            &host,
            &tracker,
            g.as_ptr() as usize,
            rd_tiled,
            tiled_layout.clone(),
            readable_query_for(g.as_ptr() as usize, g.len()),
        );
        assert_eq!(b.upload_initial_or_mark_pending(&host, true, true), 0);
        tracker.register_inline_xbox_texture(&host, &b);
        backings.push(b);
    }
    assert_eq!(tracker.bucket_counts().pending_hot, total);

    // Hot pending submit must obey MAX_PENDING_TILED_SCANS_PER_SUBMIT (256), not scan all 296.
    tracker.flush_all_mapped().unwrap();
    assert_eq!(
        tracker.last_walk_stats().pending_hot_visited,
        MAX_PENDING_TILED_SCANS_PER_SUBMIT
    );
    assert_eq!(tracker.last_walk_stats().pending_cold_visited, 0);

    // Advance until every entry completes LINEAR_COLD_STREAK_THRESHOLD clean scans and demotes.
    let demote_turns = (total * LINEAR_COLD_STREAK_THRESHOLD as usize)
        .div_ceil(MAX_PENDING_TILED_SCANS_PER_SUBMIT)
        + 2;
    for _ in 0..demote_turns {
        tracker.flush_all_mapped().unwrap();
        if tracker.bucket_counts().pending_hot == 0 {
            break;
        }
    }
    assert_eq!(tracker.bucket_counts().pending_hot, 0);
    assert_eq!(tracker.bucket_counts().pending_cold, total);

    // Cold pending submit must obey MAX_COLD_PENDING_TILED_SCANS_PER_SUBMIT (16) on a fresh frame.
    tracker.advance_test_frame();
    tracker.flush_all_mapped().unwrap();
    assert_eq!(
        tracker.last_walk_stats().pending_cold_visited,
        MAX_COLD_PENDING_TILED_SCANS_PER_SUBMIT
    );

    // Populate the last texture and confirm round-robin reaches and uploads it across frames.
    guests[total - 1][0..4].copy_from_slice(&[1, 2, 3, 4]);
    let max_rr = total.div_ceil(MAX_COLD_PENDING_TILED_SCANS_PER_SUBMIT) + 2;
    let mut caught = false;
    for _ in 0..max_rr {
        tracker.advance_test_frame();
        tracker.flush_all_mapped().unwrap();
        if !backings[total - 1].has_pending_unpopulated() {
            caught = true;
            break;
        }
    }
    assert!(caught, "last cold pending texture must be caught via RR");
    assert_eq!(tracker.bucket_counts().pending_cold, total - 1);
}

#[test]
fn imported_and_unmapped_shadow_buffers_are_not_visited_per_submission() {
    let state = Arc::new(Mutex::new(RecordingState::default()));
    let host: Arc<dyn HostGpu> = RecordingHost::with_shared_state(Arc::clone(&state));
    let tracker = UploadTracker::with_host_and_dirty_page_tracker(&host, None);

    let import_reg = ActiveHostImportRegistry::default();
    let mut backing_mem = vec![0u8; 4096 * 4];
    let base = backing_mem.as_mut_ptr() as usize;
    let buf_desc = BufferDesc::new(
        4096,
        BufferUsage {
            constant: true,
            ..BufferUsage::default()
        },
    )
    .in_memory(MemoryClass::Upload)
    .starting_in(GpuResourceState::Common);
    let rd = D3D12_RESOURCE_DESC::buffer(4096, 0);

    // 1. Committed imported buffer.
    let id_committed_imp = host.create_buffer(&buf_desc).unwrap();
    let g1 = import_reg.try_reserve(base, 4096).unwrap();
    let alloc: Arc<dyn GuestResourceAllocator> = Arc::new(NoopGuestAllocator);
    let res_committed_imp = new_resource_with_guest_allocation_and_xbox_texture_backing(
        Arc::clone(&host),
        ResourceHandle::Buffer(id_committed_imp),
        rd,
        D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_UPLOAD),
        D3D12_HEAP_FLAG_NONE,
        MemoryClass::Upload,
        base as u64,
        &tracker,
        false,
        Some(GuestAllocation::new_imported(alloc, base, 0, g1)),
        None,
        None,
        Arc::new(DeferredTextureReaper::new_detached()),
    );

    // 2. External host import buffer.
    let id_ext = host.create_buffer(&buf_desc).unwrap();
    let g2 = import_reg.try_reserve(base + 4096, 4096).unwrap();
    let res_ext = new_resource_with_external_host_import_and_drop_hook(
        Arc::clone(&host),
        ResourceHandle::Buffer(id_ext),
        rd,
        D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
        D3D12_HEAP_FLAG_NONE,
        MemoryClass::Upload,
        (base + 4096) as u64,
        &tracker,
        base + 4096,
        Box::new(NoopPin),
        g2,
        None,
    );

    // 3. Evictable external host import buffer.
    let id_evict = host.create_buffer(&buf_desc).unwrap();
    let g3 = import_reg.try_reserve(base + 8192, 4096).unwrap();
    let evictable = Arc::new(Mutex::new(Some(ExternalHostImportBacking {
        base: (base + 8192) as u64,
        size: 4096,
        buf_id: id_evict,
        pin: Box::new(NoopPin),
        range_guard: g3,
        evicted: Arc::new(AtomicBool::new(false)),
    })));
    let res_evict = new_resource_with_evictable_external_host_import(
        Arc::clone(&host),
        ResourceHandle::Buffer(id_evict),
        rd,
        D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
        D3D12_HEAP_FLAG_NONE,
        MemoryClass::Upload,
        (base + 8192) as u64,
        &tracker,
        base + 8192,
        evictable,
        Box::new(|| {}),
    );

    // 4. Aliased host import buffer.
    let id_alias = host.create_buffer(&buf_desc).unwrap();
    let owner: Arc<dyn std::any::Any + Send + Sync> = Arc::new(1u32);
    let res_alias = new_resource_with_aliased_host_import(
        Arc::clone(&host),
        ResourceHandle::Buffer(id_alias),
        0,
        rd,
        D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
        D3D12_HEAP_FLAG_NONE,
        MemoryClass::Upload,
        (base + 12_288) as u64,
        &tracker,
        base + 12_288,
        owner,
    );

    // None of the four imported buffers may be registered or visited.
    assert_eq!(tracker.bucket_counts().total(), 0);
    assert_eq!(tracker.tracked_upload_count(), 0);
    tracker.flush_all_mapped().unwrap();
    assert_eq!(tracker.last_walk_stats().total_visited(), 0);

    // 5. Shadow Upload buffers start in Dormant and are never visited while unmapped (even under
    //    force_full_flush).
    let mut shadow_buffers = Vec::new();
    let mut shadow_ids = Vec::new();
    for _ in 0..20 {
        let (res, id) = make_upload_buffer(Arc::clone(&host), &tracker, 1024);
        shadow_buffers.push(res);
        shadow_ids.push(id);
    }
    assert_eq!(tracker.bucket_counts().dormant, 20);
    assert_eq!(tracker.bucket_counts().hot_buffers, 0);
    tracker.flush_all_mapped().unwrap();
    assert_eq!(tracker.last_walk_stats().hot_buffers_visited, 0);
    assert_eq!(tracker.last_walk_stats().total_visited(), 0);
    tracker.set_force_full_flush(true);
    tracker.flush_all_mapped().unwrap();
    assert_eq!(tracker.last_walk_stats().total_visited(), 0);
    tracker.set_force_full_flush(false);

    // Map one shadow buffer, write bytes, submit -> moves to HotBuffers and flushes.
    let mut ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(shadow_buffers[0].state.inner.map(0, &mut ptr), S_OK);
    unsafe {
        std::slice::from_raw_parts_mut(ptr.cast::<u8>(), 16).fill(0xAB);
    }
    state.lock().unwrap().map_calls.clear();
    tracker.flush_all_mapped().unwrap();
    assert_eq!(tracker.last_walk_stats().hot_buffers_visited, 1);
    assert_eq!(tracker.bucket_counts().hot_buffers, 1);
    assert_eq!(tracker.bucket_counts().dormant, 19);
    assert!(
        state
            .lock()
            .unwrap()
            .map_calls
            .iter()
            .any(|&(id, _, _)| id == shadow_ids[0])
    );

    // Unmap -> returns to Dormant on next flush and is not visited.
    shadow_buffers[0]
        .state
        .inner
        .unmap(0, Some(D3D12_RANGE { begin: 0, end: 0 }));
    tracker.flush_all_mapped().unwrap();
    assert_eq!(tracker.last_walk_stats().hot_buffers_visited, 0);
    assert_eq!(tracker.last_walk_stats().total_visited(), 0);
    assert_eq!(tracker.bucket_counts().hot_buffers, 0);
    assert_eq!(tracker.bucket_counts().dormant, 20);

    // 6. Large GuestVaSync buffer: HotBuffers -> ColdBuffers after 8 clean submits -> HotBuffers on Map.
    let large_size = GUEST_VA_SYNC_COLD_MIN_BYTES;
    let large_mem = vec![0x42u8; large_size];
    let large_readable = Arc::new(AtomicBool::new(true));
    let large_query = make_guest_va_sync_query(
        large_mem.as_ptr() as usize,
        large_size,
        Arc::clone(&large_readable),
    );
    let large_sync = GuestVaSync::with_initial(
        large_mem.as_ptr() as usize,
        large_size,
        large_query,
        large_mem.clone(),
    );
    let (gvs_res, _) = make_guest_va_sync_buffer(
        Arc::clone(&host),
        &tracker,
        large_mem.as_ptr() as u64,
        large_size,
        large_sync,
    );
    assert_eq!(tracker.bucket_counts().hot_buffers, 1);
    for _ in 0..GUEST_VA_SYNC_COLD_STREAK_THRESHOLD {
        tracker.flush_all_mapped().unwrap();
    }
    assert_eq!(tracker.bucket_counts().hot_buffers, 0);
    assert_eq!(tracker.bucket_counts().cold_buffers, 1);

    assert_eq!(gvs_res.state.inner.map(0, &mut ptr), S_OK);
    tracker.flush_all_mapped().unwrap();
    assert_eq!(tracker.bucket_counts().hot_buffers, 1);
    assert_eq!(tracker.bucket_counts().cold_buffers, 0);
    assert_eq!(tracker.last_walk_stats().hot_buffers_visited, 1);
    assert_eq!(tracker.last_walk_stats().cold_buffers_visited, 0);

    drop((
        gvs_res,
        shadow_buffers,
        res_alias,
        res_evict,
        res_ext,
        res_committed_imp,
    ));
    host.destroy_buffer(id_alias);
    let _ = (&backing_mem, &large_mem);
}

#[test]
fn inline_host_weak_omitted_for_tracker_host_and_kept_for_overrides() {
    let state = Arc::new(Mutex::new(RecordingState::default()));
    let host1: Arc<dyn HostGpu> = RecordingHost::with_shared_state(Arc::clone(&state));
    let host2: Arc<dyn HostGpu> = RecordingHost::with_shared_state(Arc::clone(&state));
    let tracker = UploadTracker::with_host_and_dirty_page_tracker(&host1, None);

    let rd_lin = make_tex_desc(
        4,
        2,
        1,
        1,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_TEXTURE_LAYOUT_XBOX_LINEAR,
    );
    let lin_layout = compute_xbox_texture_layout(&rd_lin).unwrap();

    // 10 inline textures sharing the tracker's own host store ZERO per-entry host Weaks.
    let guests: Vec<Vec<u8>> = (0..10).map(|_| vec![0u8; lin_layout.total_size]).collect();
    let backings: Vec<_> = guests
        .iter()
        .map(|g| {
            let b = make_inline_backing_with_query(
                &host1,
                &tracker,
                g.as_ptr() as usize,
                rd_lin,
                lin_layout.clone(),
                readable_query_for(g.as_ptr() as usize, g.len()),
            );
            tracker.register_inline_xbox_texture(&host1, &b);
            b
        })
        .collect();
    assert_eq!(tracker.tracked_inline_count(), 10);
    assert_eq!(tracker.inline_host_override_count(), 0);

    // Registering against a different host stores exactly 1 override.
    let guest_other = vec![0x7Au8; lin_layout.total_size];
    let backing_other = make_inline_backing_with_query(
        &host2,
        &tracker,
        guest_other.as_ptr() as usize,
        rd_lin,
        lin_layout.clone(),
        readable_query_for(guest_other.as_ptr() as usize, guest_other.len()),
    );
    tracker.register_inline_xbox_texture(&host2, &backing_other);
    assert_eq!(tracker.tracked_inline_count(), 11);
    assert_eq!(tracker.inline_host_override_count(), 1);

    // Dropping host2 while backing_other is still held prunes the dead override cleanly.
    drop(host2);
    tracker.flush_all_mapped().unwrap();
    assert_eq!(tracker.tracked_inline_count(), 10);
    assert_eq!(tracker.inline_host_override_count(), 0);
    assert_eq!(tracker.last_walk_stats().dead_pruned, 1);

    // Standalone UploadTracker::default() has no bound host -> keeps an override and flushes.
    let standalone = UploadTracker::default();
    let mut g_sa = vec![0u8; lin_layout.total_size];
    let b_sa = make_inline_backing_with_query(
        &host1,
        &standalone,
        g_sa.as_ptr() as usize,
        rd_lin,
        lin_layout,
        readable_query_for(g_sa.as_ptr() as usize, g_sa.len()),
    );
    standalone.register_inline_xbox_texture(&host1, &b_sa);
    assert_eq!(standalone.inline_host_override_count(), 1);
    g_sa[0..4].copy_from_slice(&[9, 8, 7, 6]);
    state.lock().unwrap().captured_copies.clear();
    standalone.flush_all_mapped().unwrap();
    assert!(
        state
            .lock()
            .unwrap()
            .captured_copies
            .iter()
            .any(|(c, _)| c.texture.texture == b_sa.tex_id)
    );

    drop((backings, backing_other));
    let _ = (&guests, &guest_other);
}

#[test]
fn two_thread_race_between_walk_demotion_and_concurrent_wake_never_loses_writes() {
    let state = Arc::new(Mutex::new(RecordingState::default()));
    let host: Arc<dyn HostGpu> = RecordingHost::with_shared_state(Arc::clone(&state));
    let tracker = Arc::new(UploadTracker::with_host_and_dirty_page_tracker(&host, None));

    let rd_lin = make_tex_desc(
        4,
        2,
        1,
        1,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_TEXTURE_LAYOUT_XBOX_LINEAR,
    );
    let rd_tiled = make_tex_desc(
        32,
        32,
        1,
        1,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_TEXTURE_LAYOUT_XBOX_SW_4KB_S,
    );
    let lin_layout = compute_xbox_texture_layout(&rd_lin).unwrap();
    let tiled_layout = compute_xbox_texture_layout(&rd_tiled).unwrap();

    // Saturate ColdTextures and PendingCold with 32 entries each so a lost wake-up cannot be
    // accidentally rescued by an under-full cold bucket on the very next submission.
    let cold_lin_guests: Vec<Vec<u8>> = (0..32).map(|_| vec![0u8; lin_layout.total_size]).collect();
    let cold_lin_res: Vec<_> = cold_lin_guests
        .iter()
        .map(|g| {
            make_placed_tex_with_reaper(
                &host,
                &tracker,
                g,
                rd_lin,
                readable_query_for(g.as_ptr() as usize, g.len()),
            )
            .0
        })
        .collect();
    let cold_pend_guests: Vec<Vec<u8>> = (0..32)
        .map(|_| vec![0u8; tiled_layout.total_size])
        .collect();
    let cold_pend_res: Vec<_> = cold_pend_guests
        .iter()
        .map(|g| {
            let (res, b, _) = make_placed_tex_with_reaper(
                &host,
                &tracker,
                g,
                rd_tiled,
                readable_query_for(g.as_ptr() as usize, g.len()),
            );
            assert_eq!(b.upload_initial_or_mark_pending(&host, true, true), 0);
            res
        })
        .collect();
    for _ in 0..LINEAR_COLD_STREAK_THRESHOLD {
        tracker.flush_all_mapped().unwrap();
    }
    assert_eq!(tracker.bucket_counts().cold_textures, 32);
    assert_eq!(tracker.bucket_counts().pending_cold, 32);

    // Part A: deterministic barrier-controlled race right between Step 2 (scan) and Step 3
    // (post-scan demotion). Both targets are 1 clean scan away from demoting to cold.
    let mut lin_guest = vec![0u8; lin_layout.total_size];
    let q_lin = readable_query_for(lin_guest.as_ptr() as usize, lin_guest.len());
    let (lin_res, _lin_b, lin_id) =
        make_placed_tex_with_reaper(&host, &tracker, &lin_guest, rd_lin, q_lin);

    let mut pend_guest = vec![0u8; tiled_layout.total_size];
    let q_pend = readable_query_for(pend_guest.as_ptr() as usize, pend_guest.len());
    let (pend_res, pend_b, pend_id) =
        make_placed_tex_with_reaper(&host, &tracker, &pend_guest, rd_tiled, q_pend);
    assert_eq!(pend_b.upload_initial_or_mark_pending(&host, true, true), 0);

    for _ in 0..(LINEAR_COLD_STREAK_THRESHOLD - 1) {
        tracker.flush_all_mapped().unwrap();
    }
    assert_eq!(tracker.bucket_counts().hot_textures, 1);
    assert_eq!(tracker.bucket_counts().pending_hot, 1);

    let gap = BoundedBarrier::new(2);
    *tracker.post_scan_gap.lock().unwrap() = Some(Arc::clone(&gap));
    std::thread::scope(|scope| {
        let _abort = gap.abort_guard();
        let t_flush = Arc::clone(&tracker);
        let flusher = scope.spawn(move || {
            t_flush.flush_all_mapped().unwrap();
        });
        // Wait until the flusher finished Step 2 (pushing both streaks to 4) and paused right
        // before Step 3 (post-scan reclassify).
        gap.wait("flusher reached post-scan gap");
        let mut p1: *mut c_void = std::ptr::null_mut();
        let mut p2: *mut c_void = std::ptr::null_mut();
        assert_eq!(lin_res.state.inner.map(0, &mut p1), S_OK);
        assert_eq!(pend_res.state.inner.map(0, &mut p2), S_OK);
        lin_guest[0..4].copy_from_slice(&[0xCA, 0xFE, 0xBA, 0xBE]);
        pend_guest[0..4].copy_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]);
        // Release the flusher into Step 3.
        gap.wait("release flusher into post-scan reclassify");
        flusher.join().unwrap();
    });

    // Neither mapped texture may have been demoted to ColdTextures or PendingCold.
    assert_eq!(tracker.bucket_counts().hot_textures, 2);
    assert_eq!(tracker.bucket_counts().pending_hot, 0);
    assert_eq!(tracker.bucket_counts().cold_textures, 32);
    assert_eq!(tracker.bucket_counts().pending_cold, 32);

    // Very next submission MUST upload both writes immediately.
    state.lock().unwrap().captured_copies.clear();
    tracker.flush_all_mapped().unwrap();
    {
        let st = state.lock().unwrap();
        assert!(
            st.captured_copies
                .iter()
                .any(|(c, _)| c.texture.texture == lin_id),
            "raced linear texture write must upload on the very next submission"
        );
        assert!(
            st.captured_copies
                .iter()
                .any(|(c, _)| c.texture.texture == pend_id),
            "raced pending texture write must upload on the very next submission"
        );
    }

    // Part B: free-running two-thread stress race with concurrent flush_all_mapped on Thread 1
    // and Map/Unmap/mark_pending_for_test on Thread 2 (read-only prefilled guest buffer so there
    // is zero non-atomic data race on guest RAM).
    let static_guest = vec![0xA5u8; tiled_layout.total_size];
    let q_static = readable_query_for(static_guest.as_ptr() as usize, static_guest.len());
    let (static_res, static_b, static_id) =
        make_placed_tex_with_reaper(&host, &tracker, &static_guest, rd_tiled, q_static);
    let (shadow_res, shadow_id) = make_upload_buffer(Arc::clone(&host), &tracker, 512);

    let mut shadow_ptr: *mut c_void = std::ptr::null_mut();
    let stop = BoundedGate::new();
    std::thread::scope(|scope| {
        let _stop_on_unwind = stop.release_guard();
        let t_flush = Arc::clone(&tracker);
        let stop_flush = Arc::clone(&stop);
        let flusher = scope.spawn(move || {
            while !stop_flush.is_released() {
                t_flush.flush_all_mapped().unwrap();
            }
        });

        let mut p: *mut c_void = std::ptr::null_mut();
        for iter in 0..200u32 {
            if iter % 3 == 0 {
                static_b.mark_pending_for_test(vec![0]);
            }
            assert_eq!(static_res.state.inner.map(0, &mut p), S_OK);
            static_res
                .state
                .inner
                .unmap(0, Some(D3D12_RANGE { begin: 0, end: 0 }));
            assert_eq!(shadow_res.state.inner.map(0, &mut p), S_OK);
            shadow_res
                .state
                .inner
                .unmap(0, Some(D3D12_RANGE { begin: 0, end: 0 }));
        }
        // Leave both mapped at the end of the race so the next submission must observe both.
        assert_eq!(static_res.state.inner.map(0, &mut p), S_OK);
        assert_eq!(shadow_res.state.inner.map(0, &mut shadow_ptr), S_OK);
        stop.release();
        flusher.join().unwrap();
    });

    // Write a new byte after the flusher joins so a prior snapshot cannot skip the upload.
    unsafe {
        *shadow_ptr.cast::<u8>() = 0x5A;
    }
    // Clear recordings and flush once: both mapped resources must be visited in their hot buckets.
    state.lock().unwrap().map_calls.clear();
    tracker.flush_all_mapped().unwrap();
    assert!(
        state
            .lock()
            .unwrap()
            .map_calls
            .iter()
            .any(|&(id, _, _)| id == shadow_id),
        "mapped shadow buffer must remain hot after concurrent race"
    );
    assert!(tracker.last_walk_stats().hot_textures_visited >= 3);
    assert!(tracker.last_walk_stats().hot_buffers_visited == 1);

    // Unmap the shadow buffer and confirm it returns to dormant cleanly.
    shadow_res
        .state
        .inner
        .unmap(0, Some(D3D12_RANGE { begin: 0, end: 0 }));
    tracker.flush_all_mapped().unwrap();
    assert_eq!(tracker.last_walk_stats().hot_buffers_visited, 0);
    assert_eq!(tracker.bucket_counts().hot_buffers, 0);

    // Ensure static_res stays valid until after all assertions.
    assert_eq!(static_b.tex_id, static_id);
    drop((
        shadow_res,
        static_res,
        lin_res,
        pend_res,
        cold_lin_res,
        cold_pend_res,
    ));
    let _ = (&cold_lin_guests, &cold_pend_guests, &static_guest);
}

#[test]
fn dead_entries_are_removed_without_full_walk_and_walk_counters_stay_bounded() {
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let tracker = UploadTracker::with_host_and_dirty_page_tracker(&host, None);

    let rd_tiled = make_tex_desc(
        32,
        32,
        1,
        1,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_TEXTURE_LAYOUT_XBOX_SW_4KB_S,
    );
    let rd_lin = make_tex_desc(
        4,
        2,
        1,
        1,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_TEXTURE_LAYOUT_XBOX_LINEAR,
    );
    let tiled_layout = compute_xbox_texture_layout(&rd_tiled).unwrap();
    let lin_layout = compute_xbox_texture_layout(&rd_lin).unwrap();

    let shared_zero = vec![0u8; tiled_layout.total_size.max(lin_layout.total_size)];
    let shared_query = readable_query_for(shared_zero.as_ptr() as usize, shared_zero.len());
    let uncommitted_query: VirtualAllocationQueryCallback = Arc::new(|_| None);

    // 500 static dormant placed textures + 100 unmapped dormant shadow buffers = 600 dormant.
    let mut dormant_textures: Vec<_> = (0..500)
        .map(|_| {
            make_placed_tex_with_reaper(
                &host,
                &tracker,
                &shared_zero,
                rd_tiled,
                Arc::clone(&shared_query),
            )
            .0
        })
        .collect();
    let mut dormant_buffers: Vec<_> = (0..100)
        .map(|_| make_upload_buffer(Arc::clone(&host), &tracker, 512).0)
        .collect();

    // 200 uncommitted pending inline textures -> demote to PendingCold in 4 submits.
    let mut pending_inline: Vec<_> = (0..200)
        .map(|_| {
            let b = make_inline_backing_with_query(
                &host,
                &tracker,
                shared_zero.as_ptr() as usize,
                rd_tiled,
                tiled_layout.clone(),
                Arc::clone(&uncommitted_query),
            );
            assert_eq!(b.upload_initial_or_mark_pending(&host, true, true), 0);
            tracker.register_inline_xbox_texture(&host, &b);
            b
        })
        .collect();

    // 100 static linear inline textures -> demote to ColdTextures in 4 submits.
    let mut linear_inline: Vec<_> = (0..100)
        .map(|_| {
            let b = make_inline_backing_with_query(
                &host,
                &tracker,
                shared_zero.as_ptr() as usize,
                rd_lin,
                lin_layout.clone(),
                Arc::clone(&shared_query),
            );
            tracker.register_inline_xbox_texture(&host, &b);
            b
        })
        .collect();

    for _ in 0..LINEAR_COLD_STREAK_THRESHOLD {
        tracker.flush_all_mapped().unwrap();
    }
    assert_eq!(
        tracker.bucket_counts(),
        UploadBucketCounts {
            hot_buffers: 0,
            cold_buffers: 0,
            hot_textures: 0,
            cold_textures: 100,
            pending_hot: 0,
            pending_cold: 200,
            dormant: 600,
        }
    );

    // Steady-state submission visits ONLY 16 pending_cold + 16 cold_textures = 32 of 900 live!
    tracker.flush_all_mapped().unwrap();
    let steady = tracker.last_walk_stats();
    assert_eq!(steady.events_drained, 0);
    assert_eq!(steady.dead_pruned, 0);
    assert_eq!(steady.hot_buffers_visited, 0);
    assert_eq!(steady.cold_buffers_visited, 0);
    assert_eq!(steady.hot_textures_visited, 0);
    assert_eq!(steady.pending_hot_visited, 0);
    assert_eq!(
        steady.pending_cold_visited,
        MAX_COLD_PENDING_TILED_SCANS_PER_SUBMIT
    );
    assert_eq!(
        steady.cold_textures_visited,
        MAX_COLD_LINEAR_SCANS_PER_SUBMIT
    );
    assert_eq!(
        steady.total_visited(),
        MAX_COLD_PENDING_TILED_SCANS_PER_SUBMIT + MAX_COLD_LINEAR_SCANS_PER_SUBMIT
    );

    // Drop 250 dormant textures, 50 dormant buffers, 80 pending_cold, 40 cold_textures = 420 dead.
    dormant_textures.truncate(250);
    dormant_buffers.truncate(50);
    pending_inline.truncate(120);
    linear_inline.truncate(60);

    // One flush on the next frame removes all 420 dead entries via O(1) events without walking
    // the remaining buckets.
    tracker.advance_test_frame();
    tracker.flush_all_mapped().unwrap();
    let after_drop = tracker.last_walk_stats();
    assert_eq!(after_drop.events_drained, 420);
    assert_eq!(after_drop.dead_pruned, 420);
    assert_eq!(
        after_drop.total_visited(),
        MAX_COLD_PENDING_TILED_SCANS_PER_SUBMIT + MAX_COLD_LINEAR_SCANS_PER_SUBMIT
    );
    assert_eq!(
        tracker.bucket_counts(),
        UploadBucketCounts {
            hot_buffers: 0,
            cold_buffers: 0,
            hot_textures: 0,
            cold_textures: 60,
            pending_hot: 0,
            pending_cold: 120,
            dormant: 300,
        }
    );

    // Drop all remaining cold/pending entries, leaving 300 dormant entries: zero visits!
    pending_inline.clear();
    linear_inline.clear();
    tracker.flush_all_mapped().unwrap();
    assert_eq!(tracker.last_walk_stats().events_drained, 180);
    assert_eq!(tracker.last_walk_stats().dead_pruned, 180);
    assert_eq!(tracker.last_walk_stats().total_visited(), 0);
    assert_eq!(tracker.bucket_counts().dormant, 300);

    // Subsequent flush with 300 live dormant entries does zero work.
    tracker.flush_all_mapped().unwrap();
    assert_eq!(tracker.last_walk_stats(), UploadWalkStats::default());

    drop((dormant_textures, dormant_buffers));
    let _ = &shared_zero;
}

#[test]
#[ignore = "benchmark: run with --release --ignored --nocapture"]
fn bench_upload_tracker_buckets_frame_walk() {
    const PENDING_TEXTURES: usize = 18_600;
    const STATIC_TEXTURES: usize = 25_000;
    const UNMAPPED_SHADOW_BUFFERS: usize = 300;
    const IMPORTED_BUFFERS: usize = 150;
    const COLD_GVS_BUFFERS: usize = 40;
    const HOT_MAPPED_BUFFERS: usize = 10;
    const CALLS_PER_FRAME: usize = 320;

    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let tracker = UploadTracker::with_host_and_dirty_page_tracker(&host, None);

    let rd_tiled = make_tex_desc(
        32,
        32,
        1,
        1,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_TEXTURE_LAYOUT_XBOX_SW_4KB_S,
    );
    let tiled_layout = compute_xbox_texture_layout(&rd_tiled).unwrap();
    let shared_tex_zero = vec![0u8; tiled_layout.total_size];
    let committed_tex_query =
        readable_query_for(shared_tex_zero.as_ptr() as usize, shared_tex_zero.len());
    let uncommitted_tex_query: VirtualAllocationQueryCallback = Arc::new(|_| None);

    // 18,600 pending tiled inline textures (half uncommitted, half committed-zero).
    let mut pending_backings = Vec::with_capacity(PENDING_TEXTURES);
    for idx in 0..PENDING_TEXTURES {
        let query = if idx % 2 == 0 {
            Arc::clone(&uncommitted_tex_query)
        } else {
            Arc::clone(&committed_tex_query)
        };
        let backing = make_inline_backing_with_query(
            &host,
            &tracker,
            shared_tex_zero.as_ptr() as usize,
            rd_tiled,
            tiled_layout.clone(),
            query,
        );
        assert_eq!(backing.upload_initial_or_mark_pending(&host, true, true), 0);
        tracker.register_inline_xbox_texture(&host, &backing);
        pending_backings.push(backing);
    }

    // 25,000 static placed tiled textures (dormant).
    let mut static_textures = Vec::with_capacity(STATIC_TEXTURES);
    for _ in 0..STATIC_TEXTURES {
        let (res, _, _) = make_placed_tex_with_reaper(
            &host,
            &tracker,
            &shared_tex_zero,
            rd_tiled,
            Arc::clone(&committed_tex_query),
        );
        static_textures.push(res);
    }

    // 500 buffers: 300 unmapped shadow + 150 imported + 40 large GuestVaSync + 10 mapped shadow.
    let mut unmapped_shadows = Vec::with_capacity(UNMAPPED_SHADOW_BUFFERS);
    for _ in 0..UNMAPPED_SHADOW_BUFFERS {
        unmapped_shadows.push(make_upload_buffer(Arc::clone(&host), &tracker, 4096).0);
    }
    let shared_slab = host
        .create_buffer(
            &BufferDesc::new(
                4096,
                BufferUsage {
                    constant: true,
                    ..BufferUsage::default()
                },
            )
            .in_memory(MemoryClass::Upload)
            .starting_in(GpuResourceState::Common),
        )
        .unwrap();
    let slab_owner: Arc<dyn std::any::Any + Send + Sync> = Arc::new(1u32);
    let mut imported_buffers = Vec::with_capacity(IMPORTED_BUFFERS);
    for _ in 0..IMPORTED_BUFFERS {
        imported_buffers.push(new_resource_with_aliased_host_import(
            Arc::clone(&host),
            ResourceHandle::Buffer(shared_slab),
            0,
            D3D12_RESOURCE_DESC::buffer(4096, 0),
            D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
            D3D12_HEAP_FLAG_NONE,
            MemoryClass::Upload,
            shared_tex_zero.as_ptr() as u64,
            &tracker,
            shared_tex_zero.as_ptr() as usize,
            Arc::clone(&slab_owner),
        ));
    }
    let gvs_zero = vec![0u8; GUEST_VA_SYNC_COLD_MIN_BYTES];
    let gvs_readable = Arc::new(AtomicBool::new(true));
    let gvs_query = make_guest_va_sync_query(
        gvs_zero.as_ptr() as usize,
        gvs_zero.len(),
        Arc::clone(&gvs_readable),
    );
    let mut cold_gvs_buffers = Vec::with_capacity(COLD_GVS_BUFFERS);
    for _ in 0..COLD_GVS_BUFFERS {
        let sync = GuestVaSync::with_initial(
            gvs_zero.as_ptr() as usize,
            gvs_zero.len(),
            Arc::clone(&gvs_query),
            gvs_zero.clone(),
        );
        cold_gvs_buffers.push(
            make_guest_va_sync_buffer(
                Arc::clone(&host),
                &tracker,
                gvs_zero.as_ptr() as u64,
                gvs_zero.len(),
                sync,
            )
            .0,
        );
    }
    let mut hot_mapped_buffers = Vec::with_capacity(HOT_MAPPED_BUFFERS);
    for _ in 0..HOT_MAPPED_BUFFERS {
        let (res, _) = make_upload_buffer(Arc::clone(&host), &tracker, 4096);
        let mut ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(res.state.inner.map(0, &mut ptr), S_OK);
        hot_mapped_buffers.push(res);
    }

    assert_eq!(tracker.inline_host_override_count(), 0);
    let initial_counts = tracker.bucket_counts();
    assert_eq!(initial_counts.pending_hot, PENDING_TEXTURES);
    assert_eq!(
        initial_counts.total(),
        PENDING_TEXTURES
            + STATIC_TEXTURES
            + UNMAPPED_SHADOW_BUFFERS
            + COLD_GVS_BUFFERS
            + HOT_MAPPED_BUFFERS
    );

    // Phase 1: 320 calls starting cold (drains all 18,600 pending textures into PendingCold and
    // demotes all 40 large GuestVaSync buffers into ColdBuffers).
    let t_cold = Instant::now();
    for _ in 0..CALLS_PER_FRAME {
        tracker.flush_all_mapped().unwrap();
    }
    let cold_ms = t_cold.elapsed().as_secs_f64() * 1000.0;
    let after_cold_counts = tracker.bucket_counts();
    let after_cold_total = tracker.total_walk_stats();
    println!(
        "phase=cold_start calls={CALLS_PER_FRAME} pending={PENDING_TEXTURES} \
         static={STATIC_TEXTURES} buffers=500 elapsed_ms={cold_ms:.2} \
         us_per_call={:.1} visited_total={} counts={after_cold_counts:?}",
        cold_ms * 1000.0 / CALLS_PER_FRAME as f64,
        after_cold_total.total_visited(),
    );

    // Phase 2: steady-state 320 calls (typical frame after initial demotion).
    assert_eq!(after_cold_counts.pending_hot, 0);
    assert_eq!(after_cold_counts.pending_cold, PENDING_TEXTURES);
    assert_eq!(after_cold_counts.cold_buffers, COLD_GVS_BUFFERS);
    assert_eq!(after_cold_counts.hot_buffers, HOT_MAPPED_BUFFERS);
    assert_eq!(
        after_cold_counts.dormant,
        STATIC_TEXTURES + UNMAPPED_SHADOW_BUFFERS
    );

    let before_steady = tracker.total_walk_stats();
    let t_steady = Instant::now();
    for _ in 0..CALLS_PER_FRAME {
        tracker.flush_all_mapped().unwrap();
    }
    let steady_ms = t_steady.elapsed().as_secs_f64() * 1000.0;
    let after_steady = tracker.total_walk_stats();
    let steady_visited = after_steady
        .total_visited()
        .saturating_sub(before_steady.total_visited());
    let last = tracker.last_walk_stats();
    println!(
        "phase=steady_state calls={CALLS_PER_FRAME} pending={PENDING_TEXTURES} \
         static={STATIC_TEXTURES} buffers=500 elapsed_ms={steady_ms:.2} \
         us_per_call={:.1} visited_total={steady_visited} visited_per_call={} \
         last_walk={last:?}",
        steady_ms * 1000.0 / CALLS_PER_FRAME as f64,
        last.total_visited(),
    );
    assert_eq!(
        last.total_visited(),
        HOT_MAPPED_BUFFERS,
        "subsequent submits in the same frame skip already-exhausted cold budgets"
    );

    drop((
        hot_mapped_buffers,
        cold_gvs_buffers,
        imported_buffers,
        unmapped_shadows,
        static_textures,
        pending_backings,
    ));
    host.destroy_buffer(shared_slab);
    let _ = (&shared_tex_zero, &gvs_zero);
}

#[test]
fn cold_and_pending_budgets_are_per_frame_with_force_full_and_dstorage_bypass() {
    let state = Arc::new(Mutex::new(RecordingState::default()));
    let host: Arc<dyn HostGpu> = RecordingHost::with_shared_state(Arc::clone(&state));
    let tracker = UploadTracker::with_host_and_dirty_page_tracker(&host, None);
    tracker.set_pending_budget_bytes(512 * 1024 * 1024);

    // Create 24 large GuestVaSync buffers (> 16), 24 tiled pending textures (> 16), and
    // 24 linear inline textures (> 16).
    let buf_count = MAX_COLD_GUEST_VA_SYNC_SCANS_PER_SUBMIT + 8;
    let mut buf_mems: Vec<Vec<u8>> = (0..buf_count)
        .map(|i| vec![(i + 1) as u8; GUEST_VA_SYNC_COLD_MIN_BYTES])
        .collect();
    let mut buf_resources = Vec::with_capacity(buf_count);
    let mut buf_ids = Vec::with_capacity(buf_count);
    for mem in &buf_mems {
        let query = readable_query_for(mem.as_ptr() as usize, mem.len());
        let sync = GuestVaSync::with_initial(mem.as_ptr() as usize, mem.len(), query, mem.clone());
        let (res, id) = make_guest_va_sync_buffer(
            Arc::clone(&host),
            &tracker,
            mem.as_ptr() as u64,
            mem.len(),
            sync,
        );
        buf_resources.push(res);
        buf_ids.push(id);
    }

    let rd_tiled = make_tex_desc(
        32,
        32,
        1,
        1,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_TEXTURE_LAYOUT_XBOX_SW_4KB_S,
    );
    let tiled_layout = compute_xbox_texture_layout(&rd_tiled).unwrap();
    let pending_count = MAX_COLD_PENDING_TILED_SCANS_PER_SUBMIT + 8;
    let pending_guests: Vec<Vec<u8>> = (0..pending_count)
        .map(|_| vec![0u8; tiled_layout.total_size])
        .collect();
    let mut pending_backings = Vec::with_capacity(pending_count);
    for g in &pending_guests {
        let b = make_inline_backing_with_query(
            &host,
            &tracker,
            g.as_ptr() as usize,
            rd_tiled,
            tiled_layout.clone(),
            readable_query_for(g.as_ptr() as usize, g.len()),
        );
        assert_eq!(b.upload_initial_or_mark_pending(&host, true, true), 0);
        tracker.register_inline_xbox_texture(&host, &b);
        pending_backings.push(b);
    }

    let rd_lin = make_tex_desc(
        8,
        8,
        1,
        1,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_TEXTURE_LAYOUT_XBOX_LINEAR,
    );
    let lin_layout = compute_xbox_texture_layout(&rd_lin).unwrap();
    let lin_count = MAX_COLD_LINEAR_SCANS_PER_SUBMIT + 8;
    let lin_guests: Vec<Vec<u8>> = (0..lin_count)
        .map(|_| vec![0x33u8; lin_layout.total_size])
        .collect();
    let mut lin_backings = Vec::with_capacity(lin_count);
    for g in &lin_guests {
        let b = make_inline_backing_with_query(
            &host,
            &tracker,
            g.as_ptr() as usize,
            rd_lin,
            lin_layout.clone(),
            readable_query_for(g.as_ptr() as usize, g.len()),
        );
        assert!(b.upload_initial_or_mark_pending(&host, true, false) > 0);
        tracker.register_inline_xbox_texture(&host, &b);
        lin_backings.push(b);
    }

    // Demote everything to its cold bucket.
    for _ in 0..(GUEST_VA_SYNC_COLD_STREAK_THRESHOLD + 2) {
        tracker.advance_test_frame();
        tracker.flush_all_mapped().unwrap();
    }
    let counts = tracker.bucket_counts();
    assert_eq!(counts.cold_buffers, buf_count);
    assert_eq!(counts.pending_cold, pending_count);
    assert_eq!(counts.cold_textures, lin_count);

    // Frame 0 (pre-present): cold budgets refresh every submit so boot/loading never starves.
    tracker.set_test_frame(0);
    let before_f0 = tracker.total_walk_stats();
    for _ in 0..3 {
        tracker.flush_all_mapped().unwrap();
    }
    let after_f0 = tracker.total_walk_stats();
    assert_eq!(
        after_f0.cold_buffers_visited - before_f0.cold_buffers_visited,
        MAX_COLD_GUEST_VA_SYNC_SCANS_PER_SUBMIT * 3
    );
    assert_eq!(
        after_f0.pending_cold_visited - before_f0.pending_cold_visited,
        MAX_COLD_PENDING_TILED_SCANS_PER_SUBMIT * 3
    );
    assert_eq!(
        after_f0.cold_textures_visited - before_f0.cold_textures_visited,
        MAX_COLD_LINEAR_SCANS_PER_SUBMIT * 3
    );

    // Frame 100: 17 submits in a SINGLE presented frame must respect the per-frame cap once!
    tracker.set_test_frame(100);
    let before_f100 = tracker.total_walk_stats();
    for _ in 0..17 {
        tracker.flush_all_mapped().unwrap();
    }
    let after_f100 = tracker.total_walk_stats();
    assert_eq!(
        after_f100.cold_buffers_visited - before_f100.cold_buffers_visited,
        MAX_COLD_GUEST_VA_SYNC_SCANS_PER_SUBMIT
    );
    assert_eq!(
        after_f100.pending_cold_visited - before_f100.pending_cold_visited,
        MAX_COLD_PENDING_TILED_SCANS_PER_SUBMIT
    );
    assert_eq!(
        after_f100.cold_textures_visited - before_f100.cold_textures_visited,
        MAX_COLD_LINEAR_SCANS_PER_SUBMIT
    );

    // Mutate the last cold buffer and notify via DirectStorage: promotes to hot & flushes
    // immediately even with ZERO cold budget left in frame 100!
    state.lock().unwrap().map_calls.clear();
    let target_idx = buf_count - 1;
    buf_mems[target_idx][0] ^= 0xFF;
    tracker.notify_guest_write(buf_mems[target_idx].as_ptr() as u64, 64);
    tracker.flush_all_mapped().unwrap();
    assert!(
        state
            .lock()
            .unwrap()
            .map_calls
            .iter()
            .any(|&(id, _, _)| id == buf_ids[target_idx]),
        "DirectStorage notify_guest_write must immediately promote and flush cold buffer"
    );
    assert_eq!(
        buf_resources[target_idx]
            .state
            .inner
            .guest_va_sync
            .as_ref()
            .unwrap()
            .clean_submit_streak(),
        0
    );

    // Frame 101: budgets reset cleanly on frame increment.
    tracker.advance_test_frame();
    tracker.flush_all_mapped().unwrap();
    let f101 = tracker.last_walk_stats();
    assert_eq!(
        f101.cold_buffers_visited,
        MAX_COLD_GUEST_VA_SYNC_SCANS_PER_SUBMIT
    );
    assert_eq!(
        f101.pending_cold_visited,
        MAX_COLD_PENDING_TILED_SCANS_PER_SUBMIT
    );
    assert_eq!(f101.cold_textures_visited, MAX_COLD_LINEAR_SCANS_PER_SUBMIT);

    // force_full bypasses all per-frame cold budgets even with 0 remaining in frame 101.
    tracker.set_force_full_flush(true);
    tracker.flush_all_mapped().unwrap();
    let forced = tracker.last_walk_stats();
    assert_eq!(forced.cold_buffers_visited, buf_count - 1);
    assert_eq!(forced.pending_cold_visited, pending_count);
    assert_eq!(forced.cold_textures_visited, lin_count);

    drop((buf_resources, pending_backings, lin_backings));
}
