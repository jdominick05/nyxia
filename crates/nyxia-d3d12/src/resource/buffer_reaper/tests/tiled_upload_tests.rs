use super::*;
use crate::resource::gfx10_swizzle::{
    DetileParams2d, DetileParams3d, detile_subresource_2d, detile_subresource_3d,
};
use crate::resource::{
    GuestVaSync, PARALLEL_TEXTURE_PREPARE_MAX_WORKERS, PARALLEL_TEXTURE_PREPARE_MIN_BYTES,
    PARALLEL_TEXTURE_PREPARE_MIN_COUNT, new_resource_with_guest_va_sync,
    parallel_texture_prepare_workers,
};
use crate::types::{
    D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_DIMENSION_TEXTURE3D,
    DXGI_FORMAT_UNKNOWN,
};

fn extract_tight_rows_from_staging(
    staging: &[u8],
    row_bytes: usize,
    row_pitch: usize,
    rows: usize,
    depth: usize,
    slice_pitch: usize,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(row_bytes * rows * depth);
    for z in 0..depth {
        for y in 0..rows {
            let off = z * slice_pitch + y * row_pitch;
            out.extend_from_slice(&staging[off..off + row_bytes]);
        }
    }
    out
}

fn make_dynamic_len_query(
    base: usize,
    readable_len: Arc<AtomicUsize>,
) -> VirtualAllocationQueryCallback {
    Arc::new(move |addr| {
        let len = readable_len.load(Ordering::Acquire);
        if len > 0 && addr >= base && addr < base + len {
            Some(GuestVirtualAllocation {
                allocation_base: base,
                allocation_size: len,
                region_base: base,
                region_size: len,
                committed: true,
                protection: 0x04, // PAGE_READWRITE
                is_physical: false,
            })
        } else {
            None
        }
    })
}

#[test]
fn tiled_mapped_clean_scan_performs_zero_detiles_and_detects_partial_end_mutation() {
    let host = Arc::new(CountingHost::new());
    host.record_tex_copies.store(true, Ordering::Release);
    let host_dyn: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
    let tracker = UploadTracker::with_host_and_dirty_page_tracker(&host_dyn, None);

    let rd = D3D12_RESOURCE_DESC {
        dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        alignment: 0,
        width: 64,
        height: 64,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: DXGI_FORMAT_R8G8B8A8_UNORM,
        sample_desc: DXGI_SAMPLE_DESC {
            count: 1,
            quality: 0,
        },
        layout: 0x109, // SW_64KB_S (64 KiB tile)
        flags: D3D12_RESOURCE_FLAG_NONE,
    };
    let layout = compute_xbox_texture_layout(&rd).expect("tiled layout");
    assert!(layout.total_size >= 65_536);
    let partial_len = 40_960usize;
    let readable_len = Arc::new(AtomicUsize::new(partial_len));
    let mut guest = vec![0u8; layout.total_size];
    for (i, b) in guest[..partial_len].iter_mut().enumerate() {
        *b = ((i.wrapping_mul(37).wrapping_add(13)) & 0xFF) as u8;
    }
    let base = guest.as_mut_ptr() as usize;
    let query = make_dynamic_len_query(base, Arc::clone(&readable_len));
    let tex_id = host
        .create_texture(&TextureDesc::texture_2d(
            64,
            64,
            Format::R8G8B8A8Unorm,
            TextureUsage {
                copy_dest: true,
                sampled: true,
                ..TextureUsage::NONE
            },
        ))
        .unwrap();
    let backing = Arc::new(XboxTextureGuestBacking::new_with_reaper(
        base,
        layout.clone(),
        query,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        Format::R8G8B8A8Unorm,
        tex_id,
        GpuResourceState::Common,
        Arc::clone(tracker.staging_reaper()),
    ));
    backing.ever_mapped.store(true, Ordering::Release);
    let res = new_resource_with_xbox_texture_backing(
        Arc::clone(&host_dyn),
        ResourceHandle::Texture {
            id: tex_id,
            format: Format::R8G8B8A8Unorm,
        },
        rd,
        D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
        D3D12_HEAP_FLAG_NONE,
        MemoryClass::Device,
        base as u64,
        &tracker,
        Arc::clone(&backing),
        Box::new(|| {}),
    );

    // Initial flush seeds the raw tiled baseline without allocating a detiled copy.
    let skipped = tracker.flush_all_mapped_skipped_clean().unwrap();
    assert_eq!(skipped, 0);
    assert_eq!(host.submits.load(Ordering::Acquire), 1);
    assert_eq!(backing.detile_count(), 1);
    assert!(backing.has_raw_tiled_baseline());
    assert!(!backing.has_detiled_last_flushed());
    let _ = host.take_recorded_tex_copies();

    // Clean scan on BOTH `prepare_dirty_upload` (via tracker) AND `upload_dirty_subresources`
    // performs ZERO CPU detiles and preserves clean-scan counts.
    let detiles_before = backing.detile_count();
    let submits_before = host.submits.load(Ordering::Acquire);
    assert_eq!(tracker.flush_all_mapped_skipped_clean().unwrap(), 1);
    assert_eq!(backing.detile_count(), detiles_before);
    assert_eq!(host.submits.load(Ordering::Acquire), submits_before);
    assert_eq!(backing.clean_submit_streak(), 1);

    assert_eq!(backing.upload_dirty_subresources(&host_dyn).unwrap(), 0);
    assert_eq!(backing.detile_count(), detiles_before);
    assert_eq!(host.submits.load(Ordering::Acquire), submits_before);
    assert_eq!(backing.clean_submit_streak(), 2);

    // Single-byte mutation right at the partial readable boundary (`partial_len - 1`) MUST be
    // detected, detiled ONCE, and produce bit-exact detiled output matching reference.
    guest[partial_len - 1] ^= 0xA5;
    assert_eq!(tracker.flush_all_mapped_skipped_clean().unwrap(), 0);
    assert_eq!(backing.detile_count(), detiles_before + 1);
    let copies = host.take_recorded_tex_copies();
    assert_eq!(copies.len(), 1);
    let sub0 = &layout.subresources[0];
    let actual_linear = extract_tight_rows_from_staging(
        &copies[0].bytes,
        sub0.row_bytes as usize,
        copies[0].row_pitch as usize,
        sub0.rows as usize,
        sub0.depth as usize,
        copies[0].slice_pitch as usize,
    );
    let mut expected_linear = vec![0u8; sub0.logical_size];
    detile_subresource_2d(
        DetileParams2d {
            mode: layout.swizzle_mode.unwrap(),
            elem_bytes: layout.block_bytes,
            width_el: sub0.row_bytes / layout.block_bytes,
            height_el: sub0.rows,
            padded_width_el: sub0.padded_width,
            base_offset: sub0.offset,
            tail_coord_x: sub0.mip_tail_coord_x,
            tail_coord_y: sub0.mip_tail_coord_y,
        },
        &guest[..partial_len],
        &mut expected_linear,
    );
    assert_eq!(actual_linear, expected_linear);

    // Shrinking the readable prefix without modifying `[0..smaller_len)` is a clamped-length
    // mismatch and MUST count as dirty on `upload_dirty_subresources` as well.
    let smaller_len = 24_576usize;
    readable_len.store(smaller_len, Ordering::Release);
    let detiles_before_shrink = backing.detile_count();
    let uploaded = backing.upload_dirty_subresources(&host_dyn).unwrap();
    assert!(uploaded > 0);
    assert_eq!(backing.detile_count(), detiles_before_shrink + 1);
    let copies = host.take_recorded_tex_copies();
    assert_eq!(copies.len(), 1);
    let actual_shrunk = extract_tight_rows_from_staging(
        &copies[0].bytes,
        sub0.row_bytes as usize,
        copies[0].row_pitch as usize,
        sub0.rows as usize,
        sub0.depth as usize,
        copies[0].slice_pitch as usize,
    );
    let mut expected_shrunk = vec![0u8; sub0.logical_size];
    detile_subresource_2d(
        DetileParams2d {
            mode: layout.swizzle_mode.unwrap(),
            elem_bytes: layout.block_bytes,
            width_el: sub0.row_bytes / layout.block_bytes,
            height_el: sub0.rows,
            padded_width_el: sub0.padded_width,
            base_offset: sub0.offset,
            tail_coord_x: sub0.mip_tail_coord_x,
            tail_coord_y: sub0.mip_tail_coord_y,
        },
        &guest[..smaller_len],
        &mut expected_shrunk,
    );
    assert_eq!(actual_shrunk, expected_shrunk);

    // Next scan at the same clamped length is clean with ZERO detiles.
    let detiles_after_shrink = backing.detile_count();
    assert_eq!(backing.upload_dirty_subresources(&host_dyn).unwrap(), 0);
    assert_eq!(backing.detile_count(), detiles_after_shrink);

    // Memory ledger: the raw tiled baseline is counted until the backing drops.
    let baselines = Arc::clone(tracker.staging_reaper().baselines());
    assert_eq!(baselines.bytes(), (0, layout.total_size as u64));
    drop(res);
    drop(backing);
    assert_eq!(baselines.bytes(), (0, 0));
}

#[test]
fn tiled_mip_tail_overlap_and_covering_range_overflow_fallback_are_sound() {
    // Part A: shared mip-tail overlap invalidation (no missed updates, no ping-pong).
    let host = Arc::new(CountingHost::new());
    host.record_tex_copies.store(true, Ordering::Release);
    let host_dyn: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
    let rd = D3D12_RESOURCE_DESC {
        dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        alignment: 0,
        width: 128,
        height: 128,
        depth_or_array_size: 1,
        mip_levels: 5,
        format: DXGI_FORMAT_R8G8B8A8_UNORM,
        sample_desc: DXGI_SAMPLE_DESC {
            count: 1,
            quality: 0,
        },
        layout: 0x109, // SW_64KB_S (64 KiB packed mip tail)
        flags: D3D12_RESOURCE_FLAG_NONE,
    };
    let layout = compute_xbox_texture_layout(&rd).expect("multi-mip tiled layout");
    let tail_start = layout.first_mip_in_tail as usize;
    assert!(
        tail_start + 1 < layout.subresources.len(),
        "expected at least 2 mips in packed mip tail"
    );
    let mip_a = tail_start;
    let mip_b = tail_start + 1;
    let mut guest = vec![0u8; layout.total_size];
    for (i, b) in guest.iter_mut().enumerate() {
        *b = ((i.wrapping_mul(17).wrapping_add(1)) & 0xFF) as u8;
    }
    let base = guest.as_mut_ptr() as usize;
    let query = make_query_for_box(base, guest.len());
    let tex_id = host
        .create_texture(&TextureDesc {
            mip_levels: 5,
            ..TextureDesc::texture_2d(
                128,
                128,
                Format::R8G8B8A8Unorm,
                TextureUsage {
                    copy_dest: true,
                    sampled: true,
                    ..TextureUsage::NONE
                },
            )
        })
        .unwrap();
    let backing = Arc::new(XboxTextureGuestBacking::new(
        base,
        layout.clone(),
        query,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        Format::R8G8B8A8Unorm,
        tex_id,
        GpuResourceState::Common,
    ));
    backing.ever_mapped.store(true, Ordering::Release);

    // Initial upload captures all 5 mips into raw_tiled_baseline.
    assert!(backing.upload_dirty_subresources(&host_dyn).unwrap() > 0);
    assert!(backing.has_raw_tiled_baseline());
    assert!(!backing.has_detiled_last_flushed());
    let _ = host.take_recorded_tex_copies();

    let detiles_clean = backing.detile_count();
    assert_eq!(backing.upload_dirty_subresources(&host_dyn).unwrap(), 0);
    assert_eq!(backing.detile_count(), detiles_clean);

    // Mutate the shared mip-tail block (affecting both mip_a and mip_b) and upload ONLY mip_a.
    for b in &mut guest[0..65_536] {
        *b ^= 0x5A;
    }
    assert!(backing.upload_subresources(&host_dyn, &[mip_a]).unwrap() > 0);
    let _ = host.take_recorded_tex_copies();

    // Next dirty scan MUST still upload mip_b (invalidated by overlap), NOT silently absorb it.
    assert!(backing.upload_dirty_subresources(&host_dyn).unwrap() > 0);
    let copies = host.take_recorded_tex_copies();
    assert!(
        copies.iter().any(|c| c.mip == mip_b as u32),
        "mip_b must still upload after partial mip_a commit in shared tail"
    );
    // After mip_b commits, both converge with ZERO detiles on the following scan (no ping-pong).
    let detiles_converged = backing.detile_count();
    assert_eq!(backing.upload_dirty_subresources(&host_dyn).unwrap(), 0);
    assert_eq!(backing.detile_count(), detiles_converged);

    // Part B: covering_byte_range_3d overflow (`None`) falls back cleanly to detiled baseline.
    let rd3d = D3D12_RESOURCE_DESC {
        dimension: D3D12_RESOURCE_DIMENSION_TEXTURE3D,
        alignment: 0,
        width: 16,
        height: 16,
        depth_or_array_size: 16,
        mip_levels: 1,
        format: DXGI_FORMAT_R8G8B8A8_UNORM,
        sample_desc: DXGI_SAMPLE_DESC {
            count: 1,
            quality: 0,
        },
        layout: 0x109, // SW_64KB_S (3D thick S3)
        flags: D3D12_RESOURCE_FLAG_NONE,
    };
    let mut layout3d = compute_xbox_texture_layout(&rd3d).expect("3D tiled layout");
    // Force `covering_byte_range_3d` arithmetic overflow (`None`) while slice 0 (`slice_id == 0`)
    // still detiles cleanly from `[0..total_size)`.
    layout3d.subresources[0].depth = layout3d.block_slices + 1;
    layout3d.subresources[0].logical_size = (layout3d.subresources[0].row_bytes as usize)
        * (layout3d.subresources[0].rows as usize)
        * (layout3d.subresources[0].depth as usize);
    layout3d.logical_total_size = layout3d.subresources[0].logical_size;
    layout3d.subresources[0].slice_stride = usize::MAX - 1024;

    let mut guest3d = vec![0u8; layout3d.total_size];
    guest3d[0] = 0x33;
    guest3d[64] = 0x77;
    let base3d = guest3d.as_mut_ptr() as usize;
    let query3d = make_query_for_box(base3d, guest3d.len());
    let tex3d = host
        .create_texture(&TextureDesc {
            dimension: gantry_host_api::resource::TextureDimension::D3,
            format: Format::R8G8B8A8Unorm,
            width: 16,
            height: 16,
            depth: layout3d.subresources[0].depth,
            mip_levels: 1,
            array_layers: 1,
            sample_count: 1,
            usage: TextureUsage {
                copy_dest: true,
                sampled: true,
                ..TextureUsage::NONE
            },
            memory: MemoryClass::Device,
            initial_state: GpuResourceState::Common,
        })
        .unwrap();
    let backing3d = Arc::new(XboxTextureGuestBacking::new(
        base3d,
        layout3d.clone(),
        query3d,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        Format::R8G8B8A8Unorm,
        tex3d,
        GpuResourceState::Common,
    ));
    backing3d.ever_mapped.store(true, Ordering::Release);

    assert!(backing3d.upload_dirty_subresources(&host_dyn).unwrap() > 0);
    assert!(backing3d.has_detiled_last_flushed());
    let _ = host.take_recorded_tex_copies();

    // Clean scan uses the detiled fallback and skips re-upload cleanly.
    assert_eq!(backing3d.upload_dirty_subresources(&host_dyn).unwrap(), 0);
    assert_eq!(backing3d.clean_submit_streak(), 1);
    assert!(
        backing3d
            .prepare_dirty_upload(&host_dyn, false, None)
            .unwrap()
            .is_none()
    );
    assert_eq!(backing3d.clean_submit_streak(), 2);

    // Single-byte mutation is detected via detiled fallback and matches reference.
    guest3d[0] = 0x99;
    assert!(backing3d.upload_dirty_subresources(&host_dyn).unwrap() > 0);
    let copies3d = host.take_recorded_tex_copies();
    assert_eq!(copies3d.len(), 1);
    let sub3d = &layout3d.subresources[0];
    let actual_3d = extract_tight_rows_from_staging(
        &copies3d[0].bytes,
        sub3d.row_bytes as usize,
        copies3d[0].row_pitch as usize,
        sub3d.rows as usize,
        sub3d.depth as usize,
        copies3d[0].slice_pitch as usize,
    );
    let mut expected_3d = vec![0u8; sub3d.logical_size];
    detile_subresource_3d(
        DetileParams3d {
            mode: layout3d.swizzle_mode.unwrap(),
            elem_bytes: layout3d.block_bytes,
            width_el: sub3d.row_bytes / layout3d.block_bytes,
            height_el: sub3d.rows,
            depth: sub3d.depth,
            padded_width_el: sub3d.padded_width,
            slice_stride: sub3d.slice_stride,
            macro_block_offset: sub3d.macro_block_offset,
            tail_coord_x: sub3d.mip_tail_coord_x,
            tail_coord_y: sub3d.mip_tail_coord_y,
            tail_coord_z: sub3d.mip_tail_coord_z,
        },
        &guest3d,
        &mut expected_3d,
    );
    assert_eq!(actual_3d, expected_3d);
}

#[test]
fn tiled_pending_to_ever_mapped_transition_seeds_raw_baseline() {
    let host = Arc::new(CountingHost::new());
    let host_dyn: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
    let tracker = UploadTracker::with_host_and_dirty_page_tracker(&host_dyn, None);

    let rd = D3D12_RESOURCE_DESC {
        dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        alignment: 0,
        width: 64,
        height: 64,
        depth_or_array_size: 2,
        mip_levels: 1,
        format: DXGI_FORMAT_R8G8B8A8_UNORM,
        sample_desc: DXGI_SAMPLE_DESC {
            count: 1,
            quality: 0,
        },
        layout: TEST_XBOX_TILED_LAYOUT,
        flags: D3D12_RESOURCE_FLAG_NONE,
    };
    let layout = compute_xbox_texture_layout(&rd).expect("2-slice tiled layout");
    let mut guest = vec![0u8; layout.total_size];
    let base = guest.as_mut_ptr() as usize;
    let query = make_query_for_box(base, guest.len());
    let tex_id = host
        .create_texture(&TextureDesc {
            array_layers: 2,
            ..TextureDesc::texture_2d(
                64,
                64,
                Format::R8G8B8A8Unorm,
                TextureUsage {
                    copy_dest: true,
                    sampled: true,
                    ..TextureUsage::NONE
                },
            )
        })
        .unwrap();
    let backing = Arc::new(XboxTextureGuestBacking::new_with_reaper(
        base,
        layout.clone(),
        query,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        Format::R8G8B8A8Unorm,
        tex_id,
        GpuResourceState::Common,
        Arc::clone(tracker.staging_reaper()),
    ));
    backing.mark_pending_for_test(vec![0, 1]);
    let res = new_resource_with_xbox_texture_backing(
        Arc::clone(&host_dyn),
        ResourceHandle::Texture {
            id: tex_id,
            format: Format::R8G8B8A8Unorm,
        },
        rd,
        D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
        D3D12_HEAP_FLAG_NONE,
        MemoryClass::Device,
        base as u64,
        &tracker,
        Arc::clone(&backing),
        Box::new(|| {}),
    );

    // Populate slice 0 while unmapped: uploads via pending path without retaining baseline.
    guest[layout.subresources[0].offset] = 0x42;
    tracker.flush_all_mapped().unwrap();
    assert_eq!(host.submits.load(Ordering::Acquire), 1);
    assert!(backing.has_pending_unpopulated());
    assert!(!backing.has_raw_tiled_baseline());
    assert!(!backing.has_detiled_last_flushed());

    // Transition to mapped (`Map()`) -> next flush seeds `raw_tiled_baseline`.
    let mut mapped_ptr: *mut std::ffi::c_void = std::ptr::null_mut();
    let hr = unsafe { ((*res.vtbl).map)(res.as_void_ptr(), 0, std::ptr::null(), &mut mapped_ptr) };
    assert_eq!(hr, crate::com::S_OK);
    tracker.flush_all_mapped().unwrap();
    assert!(backing.has_raw_tiled_baseline());
    assert!(!backing.has_detiled_last_flushed());

    // Clean mapped scan performs ZERO detiles across both slices.
    let detiles_before = backing.detile_count();
    assert_eq!(tracker.flush_all_mapped_skipped_clean().unwrap(), 1);
    assert_eq!(backing.detile_count(), detiles_before);

    // Populating slice 1 detiles ONLY slice 1 (slice 0 stays clean with 0 detiles) and clears
    // `pending_unpopulated`.
    guest[layout.subresources[1].offset] = 0x7E;
    tracker.flush_all_mapped().unwrap();
    assert_eq!(backing.detile_count(), detiles_before + 1);
    assert!(!backing.has_pending_unpopulated());

    // Subsequent clean scan performs ZERO detiles across both slices.
    let detiles_final = backing.detile_count();
    assert_eq!(tracker.flush_all_mapped_skipped_clean().unwrap(), 1);
    assert_eq!(backing.detile_count(), detiles_final);
}

#[test]
fn parallel_texture_prepare_matches_sequential_bit_exact_and_retries_on_error() {
    // Threshold and worker-cap boundary checks.
    assert_eq!(parallel_texture_prepare_workers(0, 1024 * 1024, 16), 1);
    assert_eq!(
        parallel_texture_prepare_workers(
            PARALLEL_TEXTURE_PREPARE_MIN_COUNT - 1,
            PARALLEL_TEXTURE_PREPARE_MIN_BYTES,
            16
        ),
        1
    );
    assert_eq!(
        parallel_texture_prepare_workers(
            PARALLEL_TEXTURE_PREPARE_MIN_COUNT,
            PARALLEL_TEXTURE_PREPARE_MIN_BYTES - 1,
            16
        ),
        1
    );
    assert_eq!(
        parallel_texture_prepare_workers(
            PARALLEL_TEXTURE_PREPARE_MIN_COUNT,
            PARALLEL_TEXTURE_PREPARE_MIN_BYTES,
            16
        ),
        PARALLEL_TEXTURE_PREPARE_MIN_COUNT
    );
    assert_eq!(
        parallel_texture_prepare_workers(32, 8 * 1024 * 1024, 64),
        PARALLEL_TEXTURE_PREPARE_MAX_WORKERS
    );

    #[derive(Debug, PartialEq, Eq)]
    struct NormalizedCopy {
        tex_index: usize,
        mip: u32,
        layer: u32,
        row_pitch: u32,
        slice_pitch: u32,
        bytes: Vec<u8>,
    }

    #[derive(Debug, PartialEq, Eq)]
    struct ScenarioReport {
        pass1_skipped: u64,
        pass1_submits: usize,
        pass1_copies: Vec<NormalizedCopy>,
        fail_err: bool,
        fail_still_pending: bool,
        retry_skipped: u64,
        retry_copies: Vec<NormalizedCopy>,
        clean_skipped: u64,
        clean_detile_delta: usize,
        final_states: Vec<(bool, bool, bool, u32)>,
    }

    let run_scenario = |worker_override: usize| -> ScenarioReport {
        let host = Arc::new(CountingHost::new());
        host.record_tex_copies.store(true, Ordering::Release);
        let host_dyn: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
        let tracker = UploadTracker::with_host_and_dirty_page_tracker(&host_dyn, None);
        tracker.set_parallel_prepare_worker_override(worker_override);

        let rd = D3D12_RESOURCE_DESC {
            dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            alignment: 0,
            width: 128,
            height: 128,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            sample_desc: DXGI_SAMPLE_DESC {
                count: 1,
                quality: 0,
            },
            layout: TEST_XBOX_TILED_LAYOUT,
            flags: D3D12_RESOURCE_FLAG_NONE,
        };
        let layout = compute_xbox_texture_layout(&rd).expect("128x128 tiled layout");
        assert!(
            layout.total_size >= 65_536,
            "6 textures must exceed PARALLEL_TEXTURE_PREPARE_MIN_BYTES (256 KiB)"
        );

        let mut tex_index_by_id: HashMap<TextureId, usize> = HashMap::new();
        let mut placed_resources = Vec::new();
        let mut backings = Vec::new();
        let mut guests: Vec<Box<[u8]>> = Vec::new();

        // 6 textures (384 KiB total):
        // 0: mapped dirty placed
        // 1: mapped dirty placed
        // 2: mapped clean placed (seeded before pass 1)
        // 3: pending newly-populated placed
        // 4: pending still-zero placed
        // 5: inline pending newly-populated
        for idx in 0..6usize {
            let mut guest = vec![0u8; layout.total_size].into_boxed_slice();
            if matches!(idx, 0 | 1 | 2 | 3 | 5) {
                for (i, b) in guest.iter_mut().enumerate() {
                    *b = ((i.wrapping_mul(idx + 3).wrapping_add(idx * 19 + 7)) & 0xFF) as u8;
                }
            }
            let base = guest.as_mut_ptr() as usize;
            let query = make_query_for_box(base, guest.len());
            let tex_id = host
                .create_texture(&TextureDesc::texture_2d(
                    128,
                    128,
                    Format::R8G8B8A8Unorm,
                    TextureUsage {
                        copy_dest: true,
                        sampled: true,
                        ..TextureUsage::NONE
                    },
                ))
                .unwrap();
            tex_index_by_id.insert(tex_id, idx);
            let backing = Arc::new(XboxTextureGuestBacking::new_with_reaper(
                base,
                layout.clone(),
                query,
                DXGI_FORMAT_R8G8B8A8_UNORM,
                Format::R8G8B8A8Unorm,
                tex_id,
                GpuResourceState::Common,
                Arc::clone(tracker.staging_reaper()),
            ));
            if matches!(idx, 0 | 1 | 2) {
                backing.ever_mapped.store(true, Ordering::Release);
            } else {
                backing.mark_pending_for_test(vec![0]);
            }
            if idx == 2 {
                // Pre-seed texture 2 so it is clean during pass 1.
                assert!(backing.upload_dirty_subresources(&host_dyn).unwrap() > 0);
                let _ = host.take_recorded_tex_copies();
                host.submits.store(0, Ordering::Release);
            }
            if idx < 5 {
                let res = new_resource_with_xbox_texture_backing(
                    Arc::clone(&host_dyn),
                    ResourceHandle::Texture {
                        id: tex_id,
                        format: Format::R8G8B8A8Unorm,
                    },
                    rd,
                    D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
                    D3D12_HEAP_FLAG_NONE,
                    MemoryClass::Device,
                    base as u64,
                    &tracker,
                    Arc::clone(&backing),
                    Box::new(|| {}),
                );
                placed_resources.push(res);
            } else {
                tracker.register_inline_xbox_texture(&host_dyn, &backing);
            }
            backings.push(backing);
            guests.push(guest);
        }

        // Also include a non-texture GuestVaSync buffer to confirm sequential buffer sync stays
        // intact alongside parallel texture preparation.
        let mut buf_mem = vec![0x5Au8; 4096].into_boxed_slice();
        let buf_base = buf_mem.as_mut_ptr() as usize;
        let buf_id = host
            .create_buffer(
                &BufferDesc::new(
                    4096,
                    BufferUsage {
                        copy_dest: true,
                        ..BufferUsage::NONE
                    },
                )
                .in_memory(MemoryClass::Upload),
            )
            .unwrap();
        let buf_rd = D3D12_RESOURCE_DESC {
            dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            alignment: 0,
            width: 4096,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: DXGI_FORMAT_UNKNOWN,
            sample_desc: DXGI_SAMPLE_DESC {
                count: 1,
                quality: 0,
            },
            layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            flags: D3D12_RESOURCE_FLAG_NONE,
        };
        let _buf_res = new_resource_with_guest_va_sync(
            Arc::clone(&host_dyn),
            ResourceHandle::Buffer(buf_id),
            buf_rd,
            D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_UPLOAD),
            D3D12_HEAP_FLAG_NONE,
            MemoryClass::Upload,
            buf_base as u64,
            &tracker,
            GuestVaSync::new(buf_base, 4096, make_query_for_box(buf_base, 4096)),
        );

        let normalize = |copies: Vec<RecordedTexCopy>| -> Vec<NormalizedCopy> {
            copies
                .into_iter()
                .map(|c| NormalizedCopy {
                    tex_index: tex_index_by_id[&c.texture],
                    mip: c.mip,
                    layer: c.layer,
                    row_pitch: c.row_pitch,
                    slice_pitch: c.slice_pitch,
                    bytes: c.bytes,
                })
                .collect()
        };

        assert_eq!(tracker.prepare_pool_worker_count(), 0);
        let pass1_skipped = tracker.flush_all_mapped_skipped_clean().unwrap();
        let expected_bg = if worker_override > 1 {
            worker_override - 1
        } else {
            0
        };
        assert_eq!(tracker.prepare_pool_worker_count(), expected_bg);
        let pass1_submits = host.submits.load(Ordering::Acquire);
        let pass1_copies = normalize(host.take_recorded_tex_copies());

        // Mutate mapped textures 0, 1, 2 and populate pending texture 4, then fail submit.
        guests[0][12] ^= 0xFF;
        guests[1][2048] ^= 0x3C;
        guests[2][65_535] ^= 0x81;
        guests[4][0] = 0xEE;
        host.fail_next_submit.store(true, Ordering::Release);
        let fail_err = tracker.flush_all_mapped().is_err();
        let _ = host.take_recorded_tex_copies();
        let fail_still_pending = backings[4].has_pending_unpopulated();

        // Retry must upload all 4 mutated/newly-populated textures cleanly in deterministic order.
        let retry_skipped = tracker.flush_all_mapped_skipped_clean().unwrap();
        let retry_copies = normalize(host.take_recorded_tex_copies());
        assert_eq!(
            tracker.prepare_pool_worker_count(),
            expected_bg,
            "repeated flushes reuse the persistent prepare pool without spawning extra threads"
        );

        // Follow-up clean pass performs ZERO detiles across all mapped textures.
        let detiles_before_clean: usize = backings.iter().map(|b| b.detile_count()).sum();
        let clean_skipped = tracker.flush_all_mapped_skipped_clean().unwrap();
        let detiles_after_clean: usize = backings.iter().map(|b| b.detile_count()).sum();

        let final_states = backings
            .iter()
            .map(|b| {
                (
                    b.has_raw_tiled_baseline(),
                    b.has_detiled_last_flushed(),
                    b.has_pending_unpopulated(),
                    b.clean_submit_streak(),
                )
            })
            .collect();

        drop((placed_resources, _buf_res, guests, buf_mem));
        ScenarioReport {
            pass1_skipped,
            pass1_submits,
            pass1_copies,
            fail_err,
            fail_still_pending,
            retry_skipped,
            retry_copies,
            clean_skipped,
            clean_detile_delta: detiles_after_clean - detiles_before_clean,
            final_states,
        }
    };

    let seq = run_scenario(1);
    let par = run_scenario(4);
    assert_eq!(par, seq);
    assert_eq!(par.pass1_submits, 1);
    assert_eq!(
        par.pass1_copies
            .iter()
            .map(|c| c.tex_index)
            .collect::<Vec<_>>(),
        vec![0, 1, 3, 5]
    );
    assert!(par.fail_err);
    assert!(par.fail_still_pending);
    assert_eq!(
        par.retry_copies
            .iter()
            .map(|c| c.tex_index)
            .collect::<Vec<_>>(),
        vec![0, 1, 2, 4]
    );
    assert_eq!(par.clean_detile_delta, 0);
}
