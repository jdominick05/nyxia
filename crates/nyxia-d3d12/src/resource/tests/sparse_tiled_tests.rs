//! Unit tests for non-contiguous (sparse) committed runs in tiled Xbox UMA textures (`#1343`).

use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use gantry_host_api::resource::{
    Format, ResourceState as GpuResourceState, TextureDesc, TextureUsage,
};
use gantry_host_api::{HostGpu, TextureId};

use super::super::gfx10_swizzle::{
    DetileParams2d, DetileParams3d, Gfx10SwizzleMode, swizzle_subresource_2d,
    swizzle_subresource_3d,
};
use super::super::upload::{
    CommittedReadableRuns, committed_readable_runs, has_any_committed_readable_guest_byte,
};
use super::*;
use crate::exports::{
    GuestMemoryPin, GuestMemoryPinner, GuestVirtualAllocation, VirtualAllocationQueryCallback,
};
use crate::trace::InlineTextureResidencyTelemetry;
use crate::types::{
    D3D12_RESOURCE_DIMENSION_TEXTURE3D, D3D12_TEXTURE_LAYOUT_XBOX_SW_4KB_S,
    DXGI_FORMAT_R8G8B8A8_UNORM,
};

struct Region {
    offset: usize,
    len: usize,
    committed: bool,
    protection: u32,
}

fn region_query(
    base: usize,
    total: usize,
    regions: Arc<Mutex<Vec<Region>>>,
) -> VirtualAllocationQueryCallback {
    Arc::new(move |addr: usize| {
        if addr < base || addr >= base + total {
            return None;
        }
        let rel = addr - base;
        let guard = regions.lock().unwrap();
        for r in guard.iter() {
            if rel >= r.offset && rel < r.offset + r.len {
                return Some(GuestVirtualAllocation {
                    allocation_base: base,
                    allocation_size: total,
                    region_base: base + r.offset,
                    region_size: r.len,
                    committed: r.committed,
                    protection: r.protection,
                    is_physical: true,
                });
            }
        }
        None
    })
}

fn make_tiled_tex(host: &Arc<dyn HostGpu>, width: u32, height: u32, mips: u16) -> TextureId {
    let mut desc = TextureDesc::texture_2d(
        width,
        height,
        Format::R8G8B8A8Unorm,
        TextureUsage {
            sampled: true,
            copy_dest: true,
            ..TextureUsage::NONE
        },
    );
    desc.mip_levels = u32::from(mips);
    host.create_texture(&desc).unwrap()
}

fn make_tiled_3d_tex(host: &Arc<dyn HostGpu>, width: u32, height: u32, depth: u32) -> TextureId {
    let desc = TextureDesc::texture_3d(
        width,
        height,
        depth,
        Format::R8G8B8A8Unorm,
        TextureUsage {
            sampled: true,
            copy_dest: true,
            ..TextureUsage::NONE
        },
    );
    host.create_texture(&desc).unwrap()
}

fn extract_uploaded_sub(
    copies: &[(BufferTextureCopy, Vec<u8>)],
    mip: u32,
    row_bytes: usize,
    rows: usize,
    depth: usize,
) -> Vec<u8> {
    let (copy, buf) = copies
        .iter()
        .rev()
        .find(|(c, _)| c.texture.subresource.base_mip == mip)
        .expect("expected upload copy for mip");
    let mut out = vec![0u8; row_bytes * rows * depth];
    for z in 0..depth {
        for y in 0..rows {
            let src_off = copy.buffer_offset as usize
                + z * copy.slice_pitch as usize
                + y * copy.row_pitch as usize;
            let dst_off = z * rows * row_bytes + y * row_bytes;
            out[dst_off..dst_off + row_bytes].copy_from_slice(&buf[src_off..src_off + row_bytes]);
        }
    }
    out
}

fn flush_prepared(prepared: PreparedTextureUpload) {
    let mut batch = TextureUploadBatch::new(BATCH_STAGING_CHUNK_BYTES);
    batch.push(prepared, |res| {
        res.expect("batch chunk flush failed");
    });
    batch.flush(|res| {
        res.expect("batch final flush failed");
    });
}

fn swizzled_pattern_2d(layout: &XboxTextureLayout, sub_idx: usize, seed: u8) -> Vec<u8> {
    let sub = &layout.subresources[sub_idx];
    let mut linear = vec![0u8; sub.logical_size];
    for (i, b) in linear.iter_mut().enumerate() {
        *b = seed
            .wrapping_add((i.wrapping_mul(17) ^ (i >> 5)) as u8)
            .max(1);
    }
    linear
}

#[test]
fn committed_readable_runs_fast_paths_coalescing_and_holes() {
    let base = 0x1000_0000usize;
    let total = 5 * 0x1000;

    // 1. Fully committed across two adjacent readable protections -> coalesced Contiguous.
    let regions = Arc::new(Mutex::new(vec![
        Region {
            offset: 0,
            len: 2 * 0x1000,
            committed: true,
            protection: 0x02, // PAGE_READONLY
        },
        Region {
            offset: 2 * 0x1000,
            len: 3 * 0x1000,
            committed: true,
            protection: 0x04, // PAGE_READWRITE
        },
    ]));
    let q = region_query(base, total, Arc::clone(&regions));
    assert_eq!(
        committed_readable_runs(&q, base as u64, total as u64),
        CommittedReadableRuns::Contiguous(total)
    );
    assert!(has_any_committed_readable_guest_byte(
        &q,
        base as u64,
        total as u64
    ));

    // 2. Trailing uncommitted hole -> prefix-only Contiguous.
    *regions.lock().unwrap() = vec![
        Region {
            offset: 0,
            len: 2 * 0x1000,
            committed: true,
            protection: 0x04,
        },
        Region {
            offset: 2 * 0x1000,
            len: 3 * 0x1000,
            committed: false,
            protection: 0x04,
        },
    ];
    assert_eq!(
        committed_readable_runs(&q, base as u64, total as u64),
        CommittedReadableRuns::Contiguous(2 * 0x1000)
    );

    // 3. Interior hole (uncommitted, NOACCESS, or PAGE_GUARD) -> Sparse with two runs.
    for (committed, prot) in [(false, 0x04), (true, 0x01), (true, 0x104)] {
        *regions.lock().unwrap() = vec![
            Region {
                offset: 0,
                len: 0x1000,
                committed: true,
                protection: 0x04,
            },
            Region {
                offset: 0x1000,
                len: 0x1000,
                committed,
                protection: prot,
            },
            Region {
                offset: 2 * 0x1000,
                len: 3 * 0x1000,
                committed: true,
                protection: 0x04,
            },
        ];
        assert_eq!(
            committed_readable_runs(&q, base as u64, total as u64),
            CommittedReadableRuns::Sparse(vec![0..0x1000, 2 * 0x1000..total])
        );
    }

    // 4. Uncommitted prefix (prefix == 0) with committed tail -> Sparse.
    *regions.lock().unwrap() = vec![
        Region {
            offset: 0,
            len: 3 * 0x1000,
            committed: false,
            protection: 0x04,
        },
        Region {
            offset: 3 * 0x1000,
            len: 2 * 0x1000,
            committed: true,
            protection: 0x04,
        },
    ];
    assert_eq!(
        committed_readable_runs(&q, base as u64, total as u64),
        CommittedReadableRuns::Sparse(vec![3 * 0x1000..total])
    );
    assert!(has_any_committed_readable_guest_byte(
        &q,
        base as u64,
        total as u64
    ));

    // 5. Completely uncommitted -> Contiguous(0).
    *regions.lock().unwrap() = vec![Region {
        offset: 0,
        len: total,
        committed: false,
        protection: 0x04,
    }];
    assert_eq!(
        committed_readable_runs(&q, base as u64, total as u64),
        CommittedReadableRuns::Contiguous(0)
    );
    assert!(!has_any_committed_readable_guest_byte(
        &q,
        base as u64,
        total as u64
    ));

    // 6. Safety guards: zero addr, zero size, overflow.
    assert_eq!(
        committed_readable_runs(&q, 0, total as u64),
        CommittedReadableRuns::Contiguous(0)
    );
    assert_eq!(
        committed_readable_runs(&q, base as u64, 0),
        CommittedReadableRuns::Contiguous(0)
    );
    assert_eq!(
        committed_readable_runs(&q, u64::MAX - 8, 64),
        CommittedReadableRuns::Contiguous(0)
    );
}

#[test]
fn tiled_2d_interior_hole_detiles_both_sides_and_heals() {
    let state = Arc::new(Mutex::new(RecordingState::default()));
    let host: Arc<dyn HostGpu> = RecordingHost::with_shared_state(Arc::clone(&state));
    // 64x64 RGBA8 SW_4KB_S occupies 16 KiB (4 x 4 KiB blocks).
    let rd = make_tex_desc(
        64,
        64,
        1,
        1,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_TEXTURE_LAYOUT_XBOX_SW_4KB_S,
    );
    let layout = compute_xbox_texture_layout(&rd).unwrap();
    let total = layout.total_size;
    assert!(total >= 4 * 0x1000);

    let sub0 = layout.subresources[0].clone();
    let params = DetileParams2d {
        mode: Gfx10SwizzleMode::Sw4KBS,
        elem_bytes: layout.block_bytes,
        width_el: sub0.row_bytes / layout.block_bytes,
        height_el: sub0.rows,
        padded_width_el: sub0.padded_width,
        base_offset: sub0.offset,
        tail_coord_x: sub0.mip_tail_coord_x,
        tail_coord_y: sub0.mip_tail_coord_y,
    };
    let full_linear = swizzled_pattern_2d(&layout, 0, 0x21);
    let mut guest = vec![0u8; total];
    swizzle_subresource_2d(params, &full_linear, &mut guest);

    // Put an uncommitted 4 KiB hole in the middle [0x1000 .. 0x2000).
    let hole = 0x1000..0x2000;
    let mut expected_with_hole_tiled = guest.clone();
    expected_with_hole_tiled[hole.clone()].fill(0);
    let mut expected_with_hole_linear = vec![0u8; sub0.logical_size];
    super::super::gfx10_swizzle::detile_subresource_2d(
        params,
        &expected_with_hole_tiled,
        &mut expected_with_hole_linear,
    );

    // Poison the hole bytes in guest memory: if we ever read them, detiled output will mismatch!
    guest[hole.clone()].fill(0xAA);

    let base = guest.as_ptr() as usize;
    let regions = Arc::new(Mutex::new(vec![
        Region {
            offset: 0,
            len: 0x1000,
            committed: true,
            protection: 0x04,
        },
        Region {
            offset: 0x1000,
            len: 0x1000,
            committed: false,
            protection: 0x04,
        },
        Region {
            offset: 0x2000,
            len: total - 0x2000,
            committed: true,
            protection: 0x04,
        },
    ]));
    let tex_id = make_tiled_tex(&host, 64, 64, 1);
    let backing = Arc::new(XboxTextureGuestBacking::new(
        base,
        layout.clone(),
        region_query(base, total, Arc::clone(&regions)),
        rd.format,
        Format::R8G8B8A8Unorm,
        tex_id,
        GpuResourceState::Common,
    ));

    // Initial scan uploads committed bytes before AND after the hole, leaves hole zeroed, and
    // keeps level 0 in `pending_unpopulated` because it is partial.
    assert!(backing.upload_initial_or_mark_pending(&host, true, true) > 0);
    {
        let st = state.lock().unwrap();
        let got = extract_uploaded_sub(
            &st.captured_copies,
            0,
            sub0.row_bytes as usize,
            sub0.rows as usize,
            1,
        );
        assert_eq!(got, expected_with_hole_linear);
    }
    assert_eq!(backing.pending_subresources(), vec![0]);

    // Heal the hole with the real swizzled bytes and commit it.
    let mut real_full_tiled = vec![0u8; total];
    swizzle_subresource_2d(params, &full_linear, &mut real_full_tiled);
    guest[hole.clone()].copy_from_slice(&real_full_tiled[hole]);
    *regions.lock().unwrap() = vec![Region {
        offset: 0,
        len: total,
        committed: true,
        protection: 0x04,
    }];

    // `prepare_pending_upload` must see the level grew from partial to whole and complete it.
    let prepared = backing
        .prepare_pending_upload(&host, false, None)
        .unwrap()
        .expect("hole healing must trigger upload");
    flush_prepared(prepared);
    {
        let st = state.lock().unwrap();
        let got = extract_uploaded_sub(
            &st.captured_copies,
            0,
            sub0.row_bytes as usize,
            sub0.rows as usize,
            1,
        );
        assert_eq!(got, full_linear);
    }
    assert!(
        backing.pending_subresources().is_empty(),
        "completed level must leave pending_unpopulated"
    );
}

#[test]
fn tiled_2d_uncommitted_prefix_uploads_committed_upper_mip() {
    let state = Arc::new(Mutex::new(RecordingState::default()));
    let host: Arc<dyn HostGpu> = RecordingHost::with_shared_state(Arc::clone(&state));
    // In GFX10 mip chains, smaller mips are placed first (offset 0) and mip 0 sits at a non-zero
    // offset. Leaving `[0 .. sub0.offset)` uncommitted gives `prefix == 0` while mip 0 IS committed.
    let rd = make_tex_desc(
        256,
        256,
        1,
        2,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_TEXTURE_LAYOUT_XBOX_SW_4KB_S,
    );
    let layout = compute_xbox_texture_layout(&rd).unwrap();
    let total = layout.total_size;
    let sub0 = layout.subresources[0].clone();
    assert!(sub0.offset > 0, "GFX10 mip 0 must start past mip 1");

    let mut guest = vec![0u8; total];
    let mip0_linear = swizzled_pattern_2d(&layout, 0, 0x45);
    let params0 = DetileParams2d {
        mode: Gfx10SwizzleMode::Sw4KBS,
        elem_bytes: layout.block_bytes,
        width_el: sub0.row_bytes / layout.block_bytes,
        height_el: sub0.rows,
        padded_width_el: sub0.padded_width,
        base_offset: sub0.offset,
        tail_coord_x: sub0.mip_tail_coord_x,
        tail_coord_y: sub0.mip_tail_coord_y,
    };
    swizzle_subresource_2d(params0, &mip0_linear, &mut guest);
    // Poison uncommitted mip 1 bytes at offset 0 so any accidental read fails loudly.
    guest[..sub0.offset].fill(0xCC);

    let base = guest.as_ptr() as usize;
    let regions = Arc::new(Mutex::new(vec![
        Region {
            offset: 0,
            len: sub0.offset,
            committed: false,
            protection: 0x04,
        },
        Region {
            offset: sub0.offset,
            len: total - sub0.offset,
            committed: true,
            protection: 0x04,
        },
    ]));
    let telemetry = Arc::new(InlineTextureResidencyTelemetry::new());
    let tex_id = make_tiled_tex(&host, 256, 256, 2);
    let backing = Arc::new(
        XboxTextureGuestBacking::new(
            base,
            layout.clone(),
            region_query(base, total, Arc::clone(&regions)),
            rd.format,
            Format::R8G8B8A8Unorm,
            tex_id,
            GpuResourceState::Common,
        )
        .with_telemetry(Arc::clone(&telemetry)),
    );

    // Offset 0 is uncommitted (`prefix == 0`), yet mip 0 IS committed so creation readability MUST
    // NOT classify the texture as completely unreadable.
    assert_eq!(backing.readable_guest_len(), 0);
    assert!(backing.has_readable_guest_bytes());
    backing.note_creation_readability();
    assert_eq!(telemetry.snapshot().unreadable_created, 0);

    // Initial scan must upload mip 0 cleanly and leave only mip 1 pending.
    assert!(backing.upload_initial_or_mark_pending(&host, true, true) > 0);
    {
        let st = state.lock().unwrap();
        let got = extract_uploaded_sub(
            &st.captured_copies,
            0,
            sub0.row_bytes as usize,
            sub0.rows as usize,
            1,
        );
        assert_eq!(got, mip0_linear);
        assert!(
            st.captured_copies
                .iter()
                .all(|(c, _)| c.texture.subresource.base_mip != 1)
        );
    }
    assert_eq!(backing.pending_subresources(), vec![1]);
}

#[test]
fn dstorage_dirty_write_after_interior_hole_triggers_reupload() {
    let state = Arc::new(Mutex::new(RecordingState::default()));
    let host: Arc<dyn HostGpu> = RecordingHost::with_shared_state(Arc::clone(&state));
    let rd = make_tex_desc(
        64,
        64,
        1,
        1,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_TEXTURE_LAYOUT_XBOX_SW_4KB_S,
    );
    let layout = compute_xbox_texture_layout(&rd).unwrap();
    let total = layout.total_size;
    let sub0 = layout.subresources[0].clone();
    let params = DetileParams2d {
        mode: Gfx10SwizzleMode::Sw4KBS,
        elem_bytes: layout.block_bytes,
        width_el: sub0.row_bytes / layout.block_bytes,
        height_el: sub0.rows,
        padded_width_el: sub0.padded_width,
        base_offset: sub0.offset,
        tail_coord_x: sub0.mip_tail_coord_x,
        tail_coord_y: sub0.mip_tail_coord_y,
    };

    let mut guest = vec![0u8; total];
    let linear_v1 = swizzled_pattern_2d(&layout, 0, 0x11);
    swizzle_subresource_2d(params, &linear_v1, &mut guest);

    let base = guest.as_ptr() as usize;
    let regions = Arc::new(Mutex::new(vec![
        Region {
            offset: 0,
            len: 0x1000,
            committed: true,
            protection: 0x04,
        },
        Region {
            offset: 0x1000,
            len: 0x1000,
            committed: false,
            protection: 0x04,
        },
        Region {
            offset: 0x2000,
            len: total - 0x2000,
            committed: true,
            protection: 0x04,
        },
    ]));
    let tex_id = make_tiled_tex(&host, 64, 64, 1);
    let backing = Arc::new(XboxTextureGuestBacking::new(
        base,
        layout.clone(),
        region_query(base, total, Arc::clone(&regions)),
        rd.format,
        Format::R8G8B8A8Unorm,
        tex_id,
        GpuResourceState::Common,
    ));

    assert!(backing.upload_initial_or_mark_pending(&host, true, true) > 0);

    // Mutate bytes exclusively AFTER the interior hole [0x2000 .. total).
    let saved_prefix = guest[..0x1000].to_vec();
    let linear_v2 = swizzled_pattern_2d(&layout, 0, 0x77);
    let mut tiled_v2 = vec![0u8; total];
    swizzle_subresource_2d(params, &linear_v2, &mut tiled_v2);
    guest[0x2000..].copy_from_slice(&tiled_v2[0x2000..]);
    assert_eq!(&guest[..0x1000], saved_prefix.as_slice());

    let mut expected_v2_tiled = guest.clone();
    expected_v2_tiled[0x1000..0x2000].fill(0);
    let mut expected_v2_linear = vec![0u8; sub0.logical_size];
    super::super::gfx10_swizzle::detile_subresource_2d(
        params,
        &expected_v2_tiled,
        &mut expected_v2_linear,
    );

    backing.mark_dstorage_dirty();
    let prev_copies = state.lock().unwrap().captured_copies.len();
    let prepared = backing
        .prepare_pending_upload(&host, false, None)
        .unwrap()
        .expect("dstorage write past hole must trigger re-upload");
    assert!(!backing.is_dstorage_dirty());
    flush_prepared(prepared);
    let st = state.lock().unwrap();
    assert!(st.captured_copies.len() > prev_copies);
    let got = extract_uploaded_sub(
        &st.captured_copies,
        0,
        sub0.row_bytes as usize,
        sub0.rows as usize,
        1,
    );
    assert_eq!(got, expected_v2_linear);
}

#[test]
fn interior_decommit_marks_given_back_and_preserves_host_content() {
    let state = Arc::new(Mutex::new(RecordingState::default()));
    let host: Arc<dyn HostGpu> = RecordingHost::with_shared_state(Arc::clone(&state));
    let rd = make_tex_desc(
        64,
        64,
        1,
        1,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_TEXTURE_LAYOUT_XBOX_SW_4KB_S,
    );
    let layout = compute_xbox_texture_layout(&rd).unwrap();
    let total = layout.total_size;
    let sub0 = layout.subresources[0].clone();
    let params = DetileParams2d {
        mode: Gfx10SwizzleMode::Sw4KBS,
        elem_bytes: layout.block_bytes,
        width_el: sub0.row_bytes / layout.block_bytes,
        height_el: sub0.rows,
        padded_width_el: sub0.padded_width,
        base_offset: sub0.offset,
        tail_coord_x: sub0.mip_tail_coord_x,
        tail_coord_y: sub0.mip_tail_coord_y,
    };
    let mut guest = vec![0u8; total];
    let linear = swizzled_pattern_2d(&layout, 0, 0x33);
    swizzle_subresource_2d(params, &linear, &mut guest);

    let base = guest.as_ptr() as usize;
    let regions = Arc::new(Mutex::new(vec![Region {
        offset: 0,
        len: total,
        committed: true,
        protection: 0x04,
    }]));
    let tex_id = make_tiled_tex(&host, 64, 64, 1);
    let backing = Arc::new(XboxTextureGuestBacking::new(
        base,
        layout,
        region_query(base, total, Arc::clone(&regions)),
        rd.format,
        Format::R8G8B8A8Unorm,
        tex_id,
        GpuResourceState::Common,
    ));

    // Upload the full contiguous texture first.
    assert!(backing.upload_initial_or_mark_pending(&host, true, true) > 0);
    assert!(!backing.has_changes_to_upload());

    // Now decommit an interior 4 KiB page.
    *regions.lock().unwrap() = vec![
        Region {
            offset: 0,
            len: 0x1000,
            committed: true,
            protection: 0x04,
        },
        Region {
            offset: 0x1000,
            len: 0x1000,
            committed: false,
            protection: 0x04,
        },
        Region {
            offset: 0x2000,
            len: total - 0x2000,
            committed: true,
            protection: 0x04,
        },
    ];
    assert_eq!(backing.compare_with_sent(), Some((0, false)));
    assert!(!backing.has_changes_to_upload());
}

struct SparsePinGuard {
    active: Arc<AtomicUsize>,
}

impl Drop for SparsePinGuard {
    fn drop(&mut self) {
        self.active.fetch_sub(1, Ordering::AcqRel);
    }
}

impl GuestMemoryPin for SparsePinGuard {}

struct SparseMutatingPinner {
    active: Arc<AtomicUsize>,
    regions: Arc<Mutex<Vec<Region>>>,
    mutate_once: AtomicBool,
    next_regions: Vec<Region>,
    pinned_ranges: Mutex<Vec<Range<usize>>>,
}

impl GuestMemoryPinner for SparseMutatingPinner {
    fn pin_readable(&self, addr: usize, size: usize) -> Option<Box<dyn GuestMemoryPin>> {
        self.pinned_ranges.lock().unwrap().push(addr..addr + size);
        if self.mutate_once.swap(false, Ordering::AcqRel) {
            let mut g = self.regions.lock().unwrap();
            g.clear();
            for r in &self.next_regions {
                g.push(Region {
                    offset: r.offset,
                    len: r.len,
                    committed: r.committed,
                    protection: r.protection,
                });
            }
        }
        self.active.fetch_add(1, Ordering::AcqRel);
        Some(Box::new(SparsePinGuard {
            active: Arc::clone(&self.active),
        }))
    }
}

#[test]
fn sparse_pin_reverification_clamps_and_drops_unreadable_runs() {
    let host: Arc<dyn HostGpu> = Arc::new(gantry_host_api::mock::MockHost::new());
    let rd = make_tex_desc(
        64,
        64,
        1,
        1,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_TEXTURE_LAYOUT_XBOX_SW_4KB_S,
    );
    let layout = compute_xbox_texture_layout(&rd).unwrap();
    let total = layout.total_size;
    let guest = vec![0x5Au8; total];
    let base = guest.as_ptr() as usize;
    let tex_id = make_tiled_tex(&host, 64, 64, 1);

    // Case 1: initially [0..0x1000, 0x2000..total]; after pinning, first run shrinks to 0x800 and
    // second run disappears completely.
    let regions = Arc::new(Mutex::new(vec![
        Region {
            offset: 0,
            len: 0x1000,
            committed: true,
            protection: 0x04,
        },
        Region {
            offset: 0x1000,
            len: 0x1000,
            committed: false,
            protection: 0x04,
        },
        Region {
            offset: 0x2000,
            len: total - 0x2000,
            committed: true,
            protection: 0x04,
        },
    ]));
    let active = Arc::new(AtomicUsize::new(0));
    let pinner = Arc::new(SparseMutatingPinner {
        active: Arc::clone(&active),
        regions: Arc::clone(&regions),
        mutate_once: AtomicBool::new(true),
        next_regions: vec![
            Region {
                offset: 0,
                len: 0x800,
                committed: true,
                protection: 0x04,
            },
            Region {
                offset: 0x800,
                len: total - 0x800,
                committed: false,
                protection: 0x04,
            },
        ],
        pinned_ranges: Mutex::new(Vec::new()),
    });
    let backing = XboxTextureGuestBacking::new(
        base,
        layout.clone(),
        region_query(base, total, Arc::clone(&regions)),
        rd.format,
        Format::R8G8B8A8Unorm,
        tex_id,
        GpuResourceState::Common,
    )
    .with_memory_pinner(Some(Arc::clone(&pinner) as Arc<dyn GuestMemoryPinner>));

    let pinned = backing
        .pin_readable_guest_bytes()
        .expect("shrunk run should remain readable");
    assert_eq!(active.load(Ordering::Acquire), 2);
    assert_eq!(
        pinner.pinned_ranges.lock().unwrap().as_slice(),
        &[base..base + 0x1000, base + 0x2000..base + total]
    );
    // Re-verification under pin MUST clamp to only the verified 0..0x800 slice.
    assert_eq!(pinned.verified_runs(), vec![0..0x800]);
    drop(pinned);
    assert_eq!(active.load(Ordering::Acquire), 0);

    // Case 2: all runs disappear after pinning -> returns None and drops all pins immediately.
    *regions.lock().unwrap() = vec![
        Region {
            offset: 0,
            len: 0x1000,
            committed: true,
            protection: 0x04,
        },
        Region {
            offset: 0x1000,
            len: 0x1000,
            committed: false,
            protection: 0x04,
        },
        Region {
            offset: 0x2000,
            len: total - 0x2000,
            committed: true,
            protection: 0x04,
        },
    ];
    let pinner_zero = Arc::new(SparseMutatingPinner {
        active: Arc::clone(&active),
        regions: Arc::clone(&regions),
        mutate_once: AtomicBool::new(true),
        next_regions: vec![Region {
            offset: 0,
            len: total,
            committed: false,
            protection: 0x04,
        }],
        pinned_ranges: Mutex::new(Vec::new()),
    });
    let backing_zero = XboxTextureGuestBacking::new(
        base,
        layout,
        region_query(base, total, regions),
        rd.format,
        Format::R8G8B8A8Unorm,
        tex_id,
        GpuResourceState::Common,
    )
    .with_memory_pinner(Some(pinner_zero));
    assert!(backing_zero.pin_readable_guest_bytes().is_none());
    assert_eq!(active.load(Ordering::Acquire), 0);
}

#[test]
fn tiled_3d_interior_hole_detiles_both_sides() {
    let state = Arc::new(Mutex::new(RecordingState::default()));
    let host: Arc<dyn HostGpu> = RecordingHost::with_shared_state(Arc::clone(&state));
    let mut rd = make_tex_desc(
        32,
        32,
        8,
        1,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_TEXTURE_LAYOUT_XBOX_SW_4KB_S,
    );
    rd.dimension = D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    let layout = compute_xbox_texture_layout(&rd).unwrap();
    let total = layout.total_size;
    assert!(
        total >= 3 * 0x1000,
        "3D layout must span multiple 4 KiB pages"
    );

    let sub0 = layout.subresources[0].clone();
    let full_linear = swizzled_pattern_2d(&layout, 0, 0x51);
    let mut guest = vec![0u8; total];
    let params = DetileParams3d {
        mode: Gfx10SwizzleMode::Sw4KBS,
        elem_bytes: layout.block_bytes,
        width_el: sub0.row_bytes / layout.block_bytes,
        height_el: sub0.rows,
        depth: sub0.depth,
        padded_width_el: sub0.padded_width,
        slice_stride: sub0.slice_stride,
        macro_block_offset: sub0.macro_block_offset,
        tail_coord_x: sub0.mip_tail_coord_x,
        tail_coord_y: sub0.mip_tail_coord_y,
        tail_coord_z: sub0.mip_tail_coord_z,
    };
    swizzle_subresource_3d(params, &full_linear, &mut guest);

    let hole = 0x1000..0x2000;
    let mut expected_tiled = guest.clone();
    expected_tiled[hole.clone()].fill(0);
    let mut expected_linear = vec![0u8; sub0.logical_size];
    super::super::gfx10_swizzle::detile_subresource_3d(
        params,
        &expected_tiled,
        &mut expected_linear,
    );

    // Poison hole bytes.
    guest[hole].fill(0xEE);

    let base = guest.as_ptr() as usize;
    let regions = Arc::new(Mutex::new(vec![
        Region {
            offset: 0,
            len: 0x1000,
            committed: true,
            protection: 0x04,
        },
        Region {
            offset: 0x1000,
            len: 0x1000,
            committed: false,
            protection: 0x04,
        },
        Region {
            offset: 0x2000,
            len: total - 0x2000,
            committed: true,
            protection: 0x04,
        },
    ]));
    let tex_id = make_tiled_3d_tex(&host, 32, 32, 8);
    let backing = XboxTextureGuestBacking::new(
        base,
        layout,
        region_query(base, total, regions),
        rd.format,
        Format::R8G8B8A8Unorm,
        tex_id,
        GpuResourceState::Common,
    );

    assert!(backing.upload_initial_or_mark_pending(&host, true, true) > 0);
    let st = state.lock().unwrap();
    let got = extract_uploaded_sub(
        &st.captured_copies,
        0,
        sub0.row_bytes as usize,
        sub0.rows as usize,
        sub0.depth as usize,
    );
    assert_eq!(got, expected_linear);
}

#[test]
fn mapped_tiled_texture_survives_interior_hole_and_heals() {
    let state = Arc::new(Mutex::new(RecordingState::default()));
    let host: Arc<dyn HostGpu> = RecordingHost::with_shared_state(Arc::clone(&state));
    let rd = make_tex_desc(
        64,
        64,
        1,
        1,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_TEXTURE_LAYOUT_XBOX_SW_4KB_S,
    );
    let layout = compute_xbox_texture_layout(&rd).unwrap();
    let total = layout.total_size;
    let sub0 = layout.subresources[0].clone();
    let params = DetileParams2d {
        mode: Gfx10SwizzleMode::Sw4KBS,
        elem_bytes: layout.block_bytes,
        width_el: sub0.row_bytes / layout.block_bytes,
        height_el: sub0.rows,
        padded_width_el: sub0.padded_width,
        base_offset: sub0.offset,
        tail_coord_x: sub0.mip_tail_coord_x,
        tail_coord_y: sub0.mip_tail_coord_y,
    };

    let full_linear = swizzled_pattern_2d(&layout, 0, 0x63);
    let mut full_tiled = vec![0u8; total];
    swizzle_subresource_2d(params, &full_linear, &mut full_tiled);
    let mut guest = full_tiled.clone();

    let base = guest.as_ptr() as usize;
    let regions = Arc::new(Mutex::new(vec![Region {
        offset: 0,
        len: total,
        committed: true,
        protection: 0x04,
    }]));
    let tex_id = make_tiled_tex(&host, 64, 64, 1);
    let backing = Arc::new(XboxTextureGuestBacking::new(
        base,
        layout,
        region_query(base, total, Arc::clone(&regions)),
        rd.format,
        Format::R8G8B8A8Unorm,
        tex_id,
        GpuResourceState::Common,
    ));
    backing.ever_mapped.store(true, Ordering::Release);

    assert!(backing.upload_dirty_subresources(&host).unwrap() > 0);
    assert!(backing.has_raw_tiled_baseline());
    assert!(!backing.has_changes_to_upload());

    // Introduce an interior hole -> raw baseline cannot compare contiguously, so dirty_check
    // reports true and upload falls back to detiled `last_flushed` with hole zeroed.
    guest[0x1000..0x2000].fill(0xBB);
    *regions.lock().unwrap() = vec![
        Region {
            offset: 0,
            len: 0x1000,
            committed: true,
            protection: 0x04,
        },
        Region {
            offset: 0x1000,
            len: 0x1000,
            committed: false,
            protection: 0x04,
        },
        Region {
            offset: 0x2000,
            len: total - 0x2000,
            committed: true,
            protection: 0x04,
        },
    ];
    assert!(backing.has_changes_to_upload());
    assert!(backing.upload_dirty_subresources(&host).unwrap() > 0);
    assert!(backing.has_detiled_last_flushed());

    // Heal the hole -> raw baseline recovers cleanly and drops the detiled fallback.
    guest[0x1000..0x2000].copy_from_slice(&full_tiled[0x1000..0x2000]);
    *regions.lock().unwrap() = vec![Region {
        offset: 0,
        len: total,
        committed: true,
        protection: 0x04,
    }];
    assert!(backing.upload_dirty_subresources(&host).unwrap() > 0);
    assert!(!backing.has_detiled_last_flushed());
    assert!(!backing.has_changes_to_upload());
}

#[test]
fn contiguous_fast_path_pins_once_and_hole_shift_changes_hash() {
    let state = Arc::new(Mutex::new(RecordingState::default()));
    let host: Arc<dyn HostGpu> = RecordingHost::with_shared_state(Arc::clone(&state));
    let rd = make_tex_desc(
        64,
        64,
        1,
        1,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_TEXTURE_LAYOUT_XBOX_SW_4KB_S,
    );
    let layout = compute_xbox_texture_layout(&rd).unwrap();
    let total = layout.total_size;
    let sub0 = layout.subresources[0].clone();
    let params = DetileParams2d {
        mode: Gfx10SwizzleMode::Sw4KBS,
        elem_bytes: layout.block_bytes,
        width_el: sub0.row_bytes / layout.block_bytes,
        height_el: sub0.rows,
        padded_width_el: sub0.padded_width,
        base_offset: sub0.offset,
        tail_coord_x: sub0.mip_tail_coord_x,
        tail_coord_y: sub0.mip_tail_coord_y,
    };
    let mut guest = vec![0u8; total];
    let linear = swizzled_pattern_2d(&layout, 0, 0x42);
    swizzle_subresource_2d(params, &linear, &mut guest);
    let base = guest.as_ptr() as usize;

    // Contiguous fast path pins the full range in a single `pin_readable` call.
    let regions = Arc::new(Mutex::new(vec![Region {
        offset: 0,
        len: total,
        committed: true,
        protection: 0x04,
    }]));
    let active = Arc::new(AtomicUsize::new(0));
    let pinner = Arc::new(SparseMutatingPinner {
        active: Arc::clone(&active),
        regions: Arc::clone(&regions),
        mutate_once: AtomicBool::new(false),
        next_regions: Vec::new(),
        pinned_ranges: Mutex::new(Vec::new()),
    });
    let tex_id = make_tiled_tex(&host, 64, 64, 1);
    let backing = XboxTextureGuestBacking::new(
        base,
        layout,
        region_query(base, total, Arc::clone(&regions)),
        rd.format,
        Format::R8G8B8A8Unorm,
        tex_id,
        GpuResourceState::Common,
    )
    .with_memory_pinner(Some(Arc::clone(&pinner) as Arc<dyn GuestMemoryPinner>));

    assert_eq!(
        backing.readable_guest_runs(),
        CommittedReadableRuns::Contiguous(total)
    );
    let pinned = backing.pin_readable_guest_bytes().unwrap();
    assert_eq!(
        pinner.pinned_ranges.lock().unwrap().as_slice(),
        &[base..base + total]
    );
    drop(pinned);
    assert_eq!(active.load(Ordering::Acquire), 0);

    // Upload with a 4 KiB hole at [0x1000..0x2000).
    *regions.lock().unwrap() = vec![
        Region {
            offset: 0,
            len: 0x1000,
            committed: true,
            protection: 0x04,
        },
        Region {
            offset: 0x1000,
            len: 0x1000,
            committed: false,
            protection: 0x04,
        },
        Region {
            offset: 0x2000,
            len: total - 0x2000,
            committed: true,
            protection: 0x04,
        },
    ];
    assert!(backing.upload_initial_or_mark_pending(&host, true, true) > 0);

    // Move the 4 KiB hole to the end [total-0x1000..total): same committed byte count, different
    // run layout -> sparse vs contiguous domain-separated hash MUST detect the change.
    *regions.lock().unwrap() = vec![
        Region {
            offset: 0,
            len: total - 0x1000,
            committed: true,
            protection: 0x04,
        },
        Region {
            offset: total - 0x1000,
            len: 0x1000,
            committed: false,
            protection: 0x04,
        },
    ];
    assert!(backing.has_changes_to_upload());
}
