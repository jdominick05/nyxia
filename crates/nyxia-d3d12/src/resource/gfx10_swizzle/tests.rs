use super::*;

fn synthetic_pattern(len: usize, seed: u32) -> Vec<u8> {
    let mut s = seed.wrapping_mul(0x9E37_79B9).wrapping_add(1);
    (0..len)
        .map(|_| {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((s >> 16) as u8).max(1)
        })
        .collect()
}

#[test]
fn all_swizzle_patterns_are_bijections() {
    let modes_2d = [
        Gfx10SwizzleMode::Sw256BS,
        Gfx10SwizzleMode::Sw256BD,
        Gfx10SwizzleMode::Sw4KBS,
        Gfx10SwizzleMode::Sw4KBD,
        Gfx10SwizzleMode::Sw64KBS,
        Gfx10SwizzleMode::Sw64KBD,
    ];
    for mode in modes_2d {
        for elem_log2 in 0..=4 {
            let bpe = 1u32 << elem_log2;
            let (bw, bh, bd) = mode.block_dims(elem_log2, false).unwrap();
            assert_eq!(bd, 1);
            let block_size = mode.block_size();
            assert_eq!((bw * bh * bpe) as usize, block_size);
            let mut seen = vec![false; block_size / bpe as usize];
            for y in 0..bh {
                for x in 0..bw {
                    let off = compute_block_offset(mode, bpe, false, x, y, 0).unwrap();
                    assert_eq!(off % bpe as usize, 0);
                    let slot = off / bpe as usize;
                    assert!(
                        !seen[slot],
                        "{mode:?} bpe={bpe} duplicate offset {off} at ({x},{y})"
                    );
                    seen[slot] = true;
                }
            }
            assert!(seen.iter().all(|&v| v));
        }
    }
    for mode in [Gfx10SwizzleMode::Sw4KBS, Gfx10SwizzleMode::Sw64KBS] {
        for elem_log2 in 0..=4 {
            let bpe = 1u32 << elem_log2;
            let (bw, bh, bd) = mode.block_dims(elem_log2, true).unwrap();
            let block_size = mode.block_size();
            assert_eq!((bw * bh * bd * bpe) as usize, block_size);
            let mut seen = vec![false; block_size / bpe as usize];
            for z in 0..bd {
                for y in 0..bh {
                    for x in 0..bw {
                        let off = compute_block_offset(mode, bpe, true, x, y, z).unwrap();
                        assert_eq!(off % bpe as usize, 0);
                        let slot = off / bpe as usize;
                        assert!(
                            !seen[slot],
                            "{mode:?} 3D bpe={bpe} duplicate offset {off} at ({x},{y},{z})"
                        );
                        seen[slot] = true;
                    }
                }
            }
            assert!(seen.iter().all(|&v| v));
        }
    }
}

#[test]
fn rbplus_4b_display_pattern_matches_rdna2_spec() {
    // RDNA2/GFX10.3 (RbPlus) 4B SW_*_D swaps bits 6 and 7 relative to Navi1x: X2 at bit 6, Y2 at bit 7.
    for mode in [
        Gfx10SwizzleMode::Sw256BD,
        Gfx10SwizzleMode::Sw4KBD,
        Gfx10SwizzleMode::Sw64KBD,
    ] {
        assert_eq!(compute_block_offset(mode, 4, false, 4, 0, 0), Some(1 << 6));
        assert_eq!(compute_block_offset(mode, 4, false, 0, 4, 0), Some(1 << 7));
    }
}

#[test]
fn round_trip_2d_all_modes_and_bpes_npot() {
    let modes = [
        Gfx10SwizzleMode::Sw256BS,
        Gfx10SwizzleMode::Sw256BD,
        Gfx10SwizzleMode::Sw4KBS,
        Gfx10SwizzleMode::Sw4KBD,
        Gfx10SwizzleMode::Sw64KBS,
        Gfx10SwizzleMode::Sw64KBD,
    ];
    let dims = [(13u32, 7u32), (37, 19), (100, 63)];
    for (mi, &mode) in modes.iter().enumerate() {
        for &bpe in &[1u32, 2, 4, 8, 16] {
            for &(w, h) in &dims {
                let layout = compute_gfx10_surface_layout(mode, false, w, h, 1, 1, bpe)
                    .expect("layout should succeed");
                let mip = &layout.mips[0];
                let params = DetileParams2d {
                    mode,
                    elem_bytes: bpe,
                    width_el: w,
                    height_el: h,
                    padded_width_el: mip.padded_width_el,
                    base_offset: 0,
                    tail_coord_x: 0,
                    tail_coord_y: 0,
                };
                let linear_len = (w * h * bpe) as usize;
                let src = synthetic_pattern(linear_len, (mi as u32 + 1) * 100 + bpe + w * 7);
                let mut tiled = vec![0u8; layout.total_size];
                let mut out = vec![0u8; linear_len];
                swizzle_subresource_2d(params, &src, &mut tiled);
                detile_subresource_2d(params, &tiled, &mut out);
                assert_eq!(out, src, "mismatch for {mode:?} bpe={bpe} {w}x{h}");
                assert!(subresource_has_nonzero_2d(params, &tiled));
            }
        }
    }
}

#[test]
fn round_trip_multi_mip_reverse_order_and_packed_tail_bc1() {
    // Test cases in BC1 (4x4 blocks, 8 BPE) under SW_4KB_S and SW_64KB_S.
    let cases = [
        // (width_px, height_px, mips, mode, expected_first_mip_in_tail)
        (512u32, 512u32, 8u32, Gfx10SwizzleMode::Sw4KBS, 3u32),
        (128, 1024, 6, Gfx10SwizzleMode::Sw4KBS, 4),
        (64, 64, 5, Gfx10SwizzleMode::Sw4KBS, 0),
        (256, 256, 7, Gfx10SwizzleMode::Sw4KBS, 2),
        (512, 512, 8, Gfx10SwizzleMode::Sw64KBS, 1),
        (256, 256, 7, Gfx10SwizzleMode::Sw64KBS, 0),
    ];

    for (ci, &(w_px, h_px, mips, mode, expected_tail)) in cases.iter().enumerate() {
        let w_el = w_px.div_ceil(4);
        let h_el = h_px.div_ceil(4);
        let bpe = 8u32;
        let layout =
            compute_gfx10_surface_layout(mode, false, w_el, h_el, 1, mips, bpe).expect("layout");
        assert_eq!(
            layout.first_mip_in_tail, expected_tail,
            "first_mip_in_tail for {w_px}x{h_px} mips={mips} {mode:?}"
        );

        // Verify exact reverse-order offsets and total_size.
        let block_size = mode.block_size();
        let mut expected_size = block_size;
        for i in (0..expected_tail).rev() {
            let m = &layout.mips[i as usize];
            assert!(!m.in_mip_tail);
            assert_eq!(m.macro_block_offset, expected_size);
            expected_size += (m.padded_width_el * m.padded_height_el * bpe) as usize;
        }
        assert_eq!(layout.total_size, expected_size);

        // Verify all elements across all mips occupy mutually disjoint byte slots!
        let mut owner = vec![u8::MAX; layout.total_size / bpe as usize];
        for (mip_idx, m) in layout.mips.iter().enumerate() {
            let params = DetileParams2d {
                mode,
                elem_bytes: bpe,
                width_el: m.width_el,
                height_el: m.height_el,
                padded_width_el: m.padded_width_el,
                base_offset: m.macro_block_offset,
                tail_coord_x: m.mip_tail_coord_x,
                tail_coord_y: m.mip_tail_coord_y,
            };
            for y in 0..m.height_el {
                for x in 0..m.width_el {
                    let (bw, bh, _) = mode.block_dims(3, false).unwrap();
                    let tx = x + m.mip_tail_coord_x;
                    let ty = y + m.mip_tail_coord_y;
                    let blk_idx = (y / bh) * (m.padded_width_el / bw) + (x / bw);
                    let off = m.macro_block_offset
                        + (blk_idx as usize) * block_size
                        + compute_block_offset(mode, bpe, false, tx % bw, ty % bh, 0).unwrap();
                    let slot = off / bpe as usize;
                    assert_eq!(
                        owner[slot],
                        u8::MAX,
                        "overlap between mip {} and mip {mip_idx} at ({x},{y}) ({w_px}x{h_px} {mode:?})",
                        owner[slot]
                    );
                    owner[slot] = mip_idx as u8;
                }
            }
            let _ = params;
        }

        // Round-trip every mip simultaneously inside the same tiled buffer.
        let mut tiled = vec![0u8; layout.total_size];
        let mut expected_mips = Vec::with_capacity(mips as usize);
        for (mip_idx, m) in layout.mips.iter().enumerate() {
            let params = DetileParams2d {
                mode,
                elem_bytes: bpe,
                width_el: m.width_el,
                height_el: m.height_el,
                padded_width_el: m.padded_width_el,
                base_offset: m.macro_block_offset,
                tail_coord_x: m.mip_tail_coord_x,
                tail_coord_y: m.mip_tail_coord_y,
            };
            let len = (m.width_el * m.height_el * bpe) as usize;
            let data = synthetic_pattern(len, (ci as u32 + 1) * 1000 + mip_idx as u32);
            swizzle_subresource_2d(params, &data, &mut tiled);
            expected_mips.push(data);
        }
        for (mip_idx, m) in layout.mips.iter().enumerate() {
            let params = DetileParams2d {
                mode,
                elem_bytes: bpe,
                width_el: m.width_el,
                height_el: m.height_el,
                padded_width_el: m.padded_width_el,
                base_offset: m.macro_block_offset,
                tail_coord_x: m.mip_tail_coord_x,
                tail_coord_y: m.mip_tail_coord_y,
            };
            let mut out = vec![0u8; expected_mips[mip_idx].len()];
            detile_subresource_2d(params, &tiled, &mut out);
            assert_eq!(out, expected_mips[mip_idx], "mip {mip_idx} mismatch");
        }
    }
}

#[test]
fn round_trip_2d_array_multi_mip() {
    let mode = Gfx10SwizzleMode::Sw4KBS;
    let bpe = 16u32; // BC7
    let w_el = 64u32;
    let h_el = 32u32;
    let array_size = 3u32;
    let mips = 5u32;
    let layout = compute_gfx10_surface_layout(mode, false, w_el, h_el, array_size, mips, bpe)
        .expect("array layout");
    let mut tiled = vec![0u8; layout.total_size];
    let mut expected = Vec::new();
    for slice in 0..array_size {
        for (mip_idx, m) in layout.mips.iter().enumerate() {
            let params = DetileParams2d {
                mode,
                elem_bytes: bpe,
                width_el: m.width_el,
                height_el: m.height_el,
                padded_width_el: m.padded_width_el,
                base_offset: (slice as usize) * layout.slice_stride + m.macro_block_offset,
                tail_coord_x: m.mip_tail_coord_x,
                tail_coord_y: m.mip_tail_coord_y,
            };
            let len = (m.width_el * m.height_el * bpe) as usize;
            let data = synthetic_pattern(len, slice * 500 + mip_idx as u32 + 17);
            swizzle_subresource_2d(params, &data, &mut tiled);
            expected.push(data);
        }
    }
    let mut idx = 0;
    for slice in 0..array_size {
        for m in &layout.mips {
            let params = DetileParams2d {
                mode,
                elem_bytes: bpe,
                width_el: m.width_el,
                height_el: m.height_el,
                padded_width_el: m.padded_width_el,
                base_offset: (slice as usize) * layout.slice_stride + m.macro_block_offset,
                tail_coord_x: m.mip_tail_coord_x,
                tail_coord_y: m.mip_tail_coord_y,
            };
            let mut out = vec![0u8; expected[idx].len()];
            detile_subresource_2d(params, &tiled, &mut out);
            assert_eq!(out, expected[idx]);
            idx += 1;
        }
    }
}

#[test]
fn round_trip_3d_thick_lut_and_multi_mip() {
    // 17x17x17 RGBA16F (8 BPE) 3D LUT under SW_4KB_S (S3 thick).
    for &(mode, w, h, d, mips) in &[
        (Gfx10SwizzleMode::Sw4KBS, 17u32, 17u32, 17u32, 1u32),
        (Gfx10SwizzleMode::Sw4KBS, 17, 17, 17, 4),
        (Gfx10SwizzleMode::Sw64KBS, 33, 19, 17, 1),
        (Gfx10SwizzleMode::Sw64KBS, 33, 19, 17, 3),
    ] {
        let bpe = 8u32;
        let layout =
            compute_gfx10_surface_layout(mode, true, w, h, d, mips, bpe).expect("3D layout");
        let mut tiled = vec![0u8; layout.total_size];
        let mut expected = Vec::new();
        for (mip_idx, m) in layout.mips.iter().enumerate() {
            let params = DetileParams3d {
                mode,
                elem_bytes: bpe,
                width_el: m.width_el,
                height_el: m.height_el,
                depth: m.depth,
                padded_width_el: m.padded_width_el,
                slice_stride: layout.slice_stride,
                macro_block_offset: m.macro_block_offset,
                tail_coord_x: m.mip_tail_coord_x,
                tail_coord_y: m.mip_tail_coord_y,
                tail_coord_z: m.mip_tail_coord_z,
            };
            let len = (m.width_el * m.height_el * m.depth * bpe) as usize;
            let data = synthetic_pattern(len, 777 + mip_idx as u32 * 31 + w);
            swizzle_subresource_3d(params, &data, &mut tiled);
            expected.push(data);
        }
        for (mip_idx, m) in layout.mips.iter().enumerate() {
            let params = DetileParams3d {
                mode,
                elem_bytes: bpe,
                width_el: m.width_el,
                height_el: m.height_el,
                depth: m.depth,
                padded_width_el: m.padded_width_el,
                slice_stride: layout.slice_stride,
                macro_block_offset: m.macro_block_offset,
                tail_coord_x: m.mip_tail_coord_x,
                tail_coord_y: m.mip_tail_coord_y,
                tail_coord_z: m.mip_tail_coord_z,
            };
            let mut out = vec![0u8; expected[mip_idx].len()];
            detile_subresource_3d(params, &tiled, &mut out);
            assert_eq!(
                out, expected[mip_idx],
                "3D {mode:?} {w}x{h}x{d} mip {mip_idx}"
            );
            assert!(subresource_has_nonzero_3d(params, &tiled));
        }
    }
}

#[test]
fn micro_tiled_multi_mip_reverse_order() {
    let mode = Gfx10SwizzleMode::Sw256BS;
    let bpe = 4u32;
    let layout =
        compute_gfx10_surface_layout(mode, false, 32, 32, 2, 4, bpe).expect("micro layout");
    assert!(layout.mips[3].macro_block_offset < layout.mips[0].macro_block_offset);
    assert_eq!(layout.mips[3].macro_block_offset, 0);
    let mut tiled = vec![0u8; layout.total_size];
    let mut expected = Vec::new();
    for slice in 0..2u32 {
        for (mip_idx, m) in layout.mips.iter().enumerate() {
            let params = DetileParams2d {
                mode,
                elem_bytes: bpe,
                width_el: m.width_el,
                height_el: m.height_el,
                padded_width_el: m.padded_width_el,
                base_offset: slice as usize * layout.slice_stride + m.macro_block_offset,
                tail_coord_x: 0,
                tail_coord_y: 0,
            };
            let data = synthetic_pattern(
                (m.width_el * m.height_el * bpe) as usize,
                slice * 99 + mip_idx as u32,
            );
            swizzle_subresource_2d(params, &data, &mut tiled);
            expected.push(data);
        }
    }
    let mut i = 0;
    for slice in 0..2u32 {
        for m in &layout.mips {
            let params = DetileParams2d {
                mode,
                elem_bytes: bpe,
                width_el: m.width_el,
                height_el: m.height_el,
                padded_width_el: m.padded_width_el,
                base_offset: slice as usize * layout.slice_stride + m.macro_block_offset,
                tail_coord_x: 0,
                tail_coord_y: 0,
            };
            let mut out = vec![0u8; expected[i].len()];
            detile_subresource_2d(params, &tiled, &mut out);
            assert_eq!(out, expected[i]);
            i += 1;
        }
    }
}

#[test]
fn unsupported_modes_and_truncated_buffers_fail_safely() {
    assert_eq!(Gfx10SwizzleMode::from_d3d12_layout(0x100), None);
    assert_eq!(Gfx10SwizzleMode::from_d3d12_layout(0x115), None); // SW_4KB_S_X
    assert_eq!(Gfx10SwizzleMode::from_d3d12_layout(0x119), None); // SW_64KB_S_X
    assert!(is_xbox_tiled_layout(0x105));
    assert!(is_xbox_tiled_layout(0x119));
    assert!(!is_xbox_tiled_layout(0x100));
    assert!(!is_xbox_tiled_layout(1));

    // 3D only supports SW_4KB_S and SW_64KB_S.
    assert!(compute_gfx10_surface_layout(Gfx10SwizzleMode::Sw256BS, true, 8, 8, 8, 1, 4).is_none());
    assert!(compute_gfx10_surface_layout(Gfx10SwizzleMode::Sw256BD, true, 8, 8, 8, 1, 4).is_none());
    assert!(compute_gfx10_surface_layout(Gfx10SwizzleMode::Sw4KBD, true, 8, 8, 8, 1, 4).is_none());
    assert!(compute_gfx10_surface_layout(Gfx10SwizzleMode::Sw64KBD, true, 8, 8, 8, 1, 4).is_none());
    assert!(compute_gfx10_surface_layout(Gfx10SwizzleMode::Sw4KBS, false, 8, 8, 1, 1, 3).is_none());

    // Truncated guest buffer must not panic; out-of-range elements remain zero.
    let params = DetileParams2d {
        mode: Gfx10SwizzleMode::Sw4KBS,
        elem_bytes: 4,
        width_el: 32,
        height_el: 32,
        padded_width_el: 32,
        base_offset: 0,
        tail_coord_x: 0,
        tail_coord_y: 0,
    };
    let short_src = vec![0xABu8; 64];
    let mut dst = vec![0u8; 32 * 32 * 4];
    detile_subresource_2d(params, &short_src, &mut dst);
    assert_eq!(&dst[0..4], &[0xAB; 4]);
    assert_eq!(&dst[dst.len() - 4..], &[0u8; 4]);
    assert!(subresource_has_nonzero_2d(params, &short_src));
    assert!(!subresource_has_nonzero_2d(params, &[]));
}

#[test]
fn packed_tail_nonzero_check_is_per_mip() {
    // 64x64 BC1 (16x16 blocks, 8 BPE) with 5 mips fits entirely in one 4KB tail block.
    let mode = Gfx10SwizzleMode::Sw4KBS;
    let bpe = 8u32;
    let layout = compute_gfx10_surface_layout(mode, false, 16, 16, 1, 5, bpe).unwrap();
    assert_eq!(layout.first_mip_in_tail, 0);
    assert_eq!(layout.total_size, 4096);

    let mut tiled = vec![0u8; layout.total_size];
    // Write only to mip 2 (not mip 0 or mip 4!).
    let m2 = &layout.mips[2];
    let p2 = DetileParams2d {
        mode,
        elem_bytes: bpe,
        width_el: m2.width_el,
        height_el: m2.height_el,
        padded_width_el: m2.padded_width_el,
        base_offset: 0,
        tail_coord_x: m2.mip_tail_coord_x,
        tail_coord_y: m2.mip_tail_coord_y,
    };
    swizzle_subresource_2d(
        p2,
        &vec![0x55u8; (m2.width_el * m2.height_el * bpe) as usize],
        &mut tiled,
    );

    for (i, m) in layout.mips.iter().enumerate() {
        let p = DetileParams2d {
            mode,
            elem_bytes: bpe,
            width_el: m.width_el,
            height_el: m.height_el,
            padded_width_el: m.padded_width_el,
            base_offset: 0,
            tail_coord_x: m.mip_tail_coord_x,
            tail_coord_y: m.mip_tail_coord_y,
        };
        assert_eq!(subresource_has_nonzero_2d(p, &tiled), i == 2, "mip {i}");
    }
}
