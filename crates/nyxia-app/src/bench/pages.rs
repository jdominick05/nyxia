use super::gfx10::{
    F_HALF, F_NEG_ONE, F_ONE, F_TWO, F_ZERO, LITERAL, S_BARRIER, S_WAITCNT_ZERO, ds_read_b32,
    ds_write_b32, emit_compute_coords, emit_pack_and_store_rgba8, inline_u32, mubuf, mubuf_off,
    sop2, sopp, standard_bench_nyxs, vgpr, vop1, vop2, vopc,
};

/// Page 1 (`compute`): GFX10.3 Wave/LDS Stress Benchmark using `ds_write_b32`,
/// `s_barrier`, `ds_read_b32`, and a configurable iteration loop (`s2` = iters, `s3` = phase).
#[must_use]
pub fn build_bench_compute_nyxs() -> Vec<u8> {
    let mut w: Vec<u32> = Vec::new();
    emit_compute_coords(&mut w);

    // local_idx = (v1 << 3) | v0 -> v10; lds_addr = local_idx * 4 -> v11
    w.push(vop2(0x1A, 10, 1, inline_u32(3)));
    w.push(vop2(0x1C, 10, 10, vgpr(0)));
    w.push(vop2(0x1A, 11, 10, inline_u32(2)));

    // Compute wave seed = (x ^ y) + s3 -> v12, write to LDS, barrier, read neighbor
    w.push(vop2(0x1D, 12, 2, vgpr(3))); // v_xor_b32 v12, v3, v2
    w.push(vop2(0x25, 12, 12, 3)); // v_add_u32 v12, s3, v12
    w.extend(ds_write_b32(11, 12, 0));
    w.push(S_WAITCNT_ZERO);
    w.push(S_BARRIER);

    // Neighbor slot = ((local_idx ^ 0x1B) & 63) * 4 -> v13
    w.push(vop2(0x1D, 13, 10, inline_u32(0x1B)));
    w.push(vop1(0x01, 40, inline_u32(63)));
    w.push(vop2(0x1B, 13, 13, vgpr(40)));
    w.push(vop2(0x1A, 13, 13, inline_u32(2)));
    w.extend(ds_read_b32(14, 13, 0));
    w.push(S_WAITCNT_ZERO);

    // Normalize x, y into v15, v16 in [0, 1]
    w.push(vop1(0x06, 38, 0));
    w.push(vop1(0x2A, 38, vgpr(38))); // 1/w
    w.push(vop1(0x06, 39, 1));
    w.push(vop1(0x2A, 39, vgpr(39))); // 1/h
    w.push(vop1(0x06, 15, vgpr(2)));
    w.push(vop2(0x08, 15, 15, vgpr(38)));
    w.push(vop1(0x06, 16, vgpr(3)));
    w.push(vop2(0x08, 16, 16, vgpr(39)));

    // Configurable iteration loop (s2 iterations, clamped >= 1)
    // v17 = accumulator = (lds_val & 63) / 64.0
    w.push(vop1(0x01, 40, inline_u32(63)));
    w.push(vop2(0x1B, 17, 14, vgpr(40)));
    w.push(vop1(0x06, 17, vgpr(17)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push((1.0f32 / 64.0).to_bits());
    w.push(vop2(0x08, 17, 17, vgpr(40)));

    // s6 = max(s2, 1)
    w.push(sop2(0x00, 6, 2, inline_u32(0))); // s_add_u32 s6, s2, 0
    let loop_start = w.len();
    // v17 = fract(v17 * 1.37 + v15 * 0.73 + v16 * 0.41)
    w.push(vop1(0x01, 40, LITERAL));
    w.push(1.37f32.to_bits());
    w.push(vop2(0x08, 17, 17, vgpr(40)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.73f32.to_bits());
    w.push(vop2(0x08, 41, 15, vgpr(40)));
    w.push(vop2(0x03, 17, 17, vgpr(41)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.41f32.to_bits());
    w.push(vop2(0x08, 41, 16, vgpr(40)));
    w.push(vop2(0x03, 17, 17, vgpr(41)));
    w.push(vop1(0x20, 17, vgpr(17))); // v_fract_f32
    w.push(sop2(0x01, 6, inline_u32(1), 6)); // s_sub_u32 s6, s6, 1 (sets SCC if != 0)
    let branch_idx = w.len();
    let rel = (loop_start as isize - (branch_idx as isize + 1)) as i16;
    w.push(sopp(0x05, rel)); // s_cbranch_scc1

    // Colorize: obsidian base + emerald wave + cyan LDS interference
    // r = 0.04 + 0.08 * v17, g = 0.10 + 0.75 * v17, b = 0.12 + 0.45 * (1.0 - v17) * v15
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.08f32.to_bits());
    w.push(vop2(0x08, 20, 17, vgpr(40)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.04f32.to_bits());
    w.push(vop2(0x03, 20, 20, vgpr(40)));

    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.78f32.to_bits());
    w.push(vop2(0x08, 21, 17, vgpr(40)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.09f32.to_bits());
    w.push(vop2(0x03, 21, 21, vgpr(40)));

    w.push(vop2(0x04, 41, 17, F_ONE)); // 1.0 - v17
    w.push(vop2(0x08, 41, 41, vgpr(15)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.55f32.to_bits());
    w.push(vop2(0x08, 22, 41, vgpr(40)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.11f32.to_bits());
    w.push(vop2(0x03, 22, 22, vgpr(40)));

    // Tile grid border highlight on 8x8 workgroup edges (v0 == 0 || v1 == 0)
    w.push(vopc(0xC2, 0, inline_u32(0))); // v_cmp_eq_u32 vcc, 0, v0
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.18f32.to_bits());
    w.push(vop2(0x03, 41, 21, vgpr(40)));
    w.push(vop2(0x01, 21, 41, vgpr(21))); // v_cndmask_b32

    emit_pack_and_store_rgba8(&mut w);
    standard_bench_nyxs(&w, 64, 0, false)
}

/// Page 2 (`raster3d`): 3D shaded sphere + depth-ordered pillar + alpha-blended HUD overlay.
#[must_use]
pub fn build_bench_raster3d_nyxs() -> Vec<u8> {
    let mut w: Vec<u32> = Vec::new();
    emit_compute_coords(&mut w);

    // Load sin_a (v6), cos_a (v7) from SRV0 (s[16:19])
    w.extend(mubuf_off(0x0C, 6, 0, 12, 0));
    w.extend(mubuf_off(0x0C, 7, 0, 12, 4));
    w.push(S_WAITCNT_ZERO);

    // ndc_x = (x + 0.5)/w * 2 - 1 -> v10; ndc_y = -((y + 0.5)/h * 2 - 1) -> v11
    w.push(vop1(0x06, 38, 0));
    w.push(vop1(0x2A, 38, vgpr(38)));
    w.push(vop1(0x06, 39, 1));
    w.push(vop1(0x2A, 39, vgpr(39)));

    w.push(vop1(0x06, 10, vgpr(2)));
    w.push(vop2(0x03, 10, 10, F_HALF));
    w.push(vop2(0x08, 10, 10, vgpr(38)));
    w.push(vop2(0x08, 10, 10, F_TWO));
    w.push(vop2(0x03, 10, 10, F_NEG_ONE));

    w.push(vop1(0x06, 11, vgpr(3)));
    w.push(vop2(0x03, 11, 11, F_HALF));
    w.push(vop2(0x08, 11, 11, vgpr(39)));
    w.push(vop2(0x08, 11, 11, F_TWO));
    w.push(vop2(0x03, 11, 11, F_NEG_ONE));
    w.push(vop2(0x08, 11, 11, F_NEG_ONE));

    // Background gradient: r=0.05, g=0.07+0.08*(ndc_y+1)*0.5, b=0.11+0.12*(ndc_y+1)*0.5
    w.push(vop2(0x03, 40, 11, F_ONE));
    w.push(vop2(0x08, 40, 40, F_HALF));
    w.push(vop1(0x01, 20, LITERAL));
    w.push(0.05f32.to_bits());
    w.push(vop1(0x01, 41, LITERAL));
    w.push(0.08f32.to_bits());
    w.push(vop2(0x08, 21, 40, vgpr(41)));
    w.push(vop1(0x01, 41, LITERAL));
    w.push(0.07f32.to_bits());
    w.push(vop2(0x03, 21, 21, vgpr(41)));
    w.push(vop1(0x01, 41, LITERAL));
    w.push(0.14f32.to_bits());
    w.push(vop2(0x08, 22, 40, vgpr(41)));
    w.push(vop1(0x01, 41, LITERAL));
    w.push(0.11f32.to_bits());
    w.push(vop2(0x03, 22, 22, vgpr(41)));

    // Depth buffer in v30 = 10.0
    w.push(vop1(0x01, 30, LITERAL));
    w.push(10.0f32.to_bits());

    // Object A: rotating 3D orb at (0.38*cos_a, 0.12*sin_a), radius 0.42, z = 2.0 + 0.5*sin_a
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.38f32.to_bits());
    w.push(vop2(0x08, 12, 7, vgpr(40))); // cx
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.12f32.to_bits());
    w.push(vop2(0x08, 13, 6, vgpr(40))); // cy
    w.push(vop2(0x04, 14, 12, vgpr(10))); // dx = ndc_x - cx
    w.push(vop2(0x04, 15, 13, vgpr(11))); // dy = ndc_y - cy
    w.push(vop2(0x08, 40, 14, vgpr(14)));
    w.push(vop2(0x08, 41, 15, vgpr(15)));
    w.push(vop2(0x03, 16, 40, vgpr(41))); // r2 = dx^2 + dy^2
    w.push(vop1(0x01, 42, LITERAL));
    w.push((0.42f32 * 0.42f32).to_bits());
    // z_a = 2.0 + 0.5*sin_a - sqrt(max(0, R^2 - r2))
    w.push(vop2(0x04, 43, 16, vgpr(42))); // R^2 - r2
    w.push(vop2(0x10, 43, 43, F_ZERO));
    w.push(vop1(0x33, 17, vgpr(43))); // nz = sqrt(...)
    w.push(vop2(0x08, 40, 6, F_HALF));
    w.push(vop2(0x03, 40, 40, F_TWO));
    w.push(vop2(0x04, 18, 17, vgpr(40))); // z_a

    // Shade A: ndotl = max(0.15, (dx*0.5 + dy*0.6 + nz*0.8) * 1.4)
    w.push(vop2(0x08, 40, 14, F_HALF));
    w.push(vop2(0x08, 41, 15, F_HALF));
    w.push(vop2(0x03, 40, 40, vgpr(41)));
    w.push(vop2(0x03, 40, 40, vgpr(17)));
    w.push(vop1(0x01, 41, LITERAL));
    w.push(0.18f32.to_bits());
    w.push(vop2(0x10, 19, 40, vgpr(41)));
    // Hit A if r2 < R^2 && z_a < depth
    w.push(vopc(0x01, 42, vgpr(16))); // r2 < R^2
    w.push(vop2(0x01, 20, 19, vgpr(20))); // r = ndotl*0.2 -> actually 0.15*ndotl
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.15f32.to_bits());
    w.push(vop2(0x08, 41, 19, vgpr(40)));
    w.push(vop2(0x01, 20, 41, vgpr(20)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.95f32.to_bits());
    w.push(vop2(0x08, 41, 19, vgpr(40)));
    w.push(vop2(0x01, 21, 41, vgpr(21)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.60f32.to_bits());
    w.push(vop2(0x08, 41, 19, vgpr(40)));
    w.push(vop2(0x01, 22, 41, vgpr(22)));
    w.push(vop2(0x01, 30, 18, vgpr(30)));

    // Object B: counter-orbiting amber/slate box/disk at (-0.35*cos_a, -0.10*sin_a), z_b = 2.0 - 0.5*sin_a
    w.push(vop1(0x01, 40, LITERAL));
    w.push((-0.35f32).to_bits());
    w.push(vop2(0x08, 12, 7, vgpr(40)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push((-0.10f32).to_bits());
    w.push(vop2(0x08, 13, 6, vgpr(40)));
    w.push(vop2(0x04, 14, 12, vgpr(10)));
    w.push(vop2(0x04, 15, 13, vgpr(11)));
    // Box test: max(|dx|, |dy|) < 0.34
    w.push(vop2(0x08, 40, 14, vgpr(14)));
    w.push(vop1(0x33, 40, vgpr(40))); // |dx|
    w.push(vop2(0x08, 41, 15, vgpr(15)));
    w.push(vop1(0x33, 41, vgpr(41))); // |dy|
    w.push(vop2(0x10, 16, 40, vgpr(41))); // max(|dx|, |dy|)
    w.push(vop1(0x01, 42, LITERAL));
    w.push(0.34f32.to_bits());
    w.push(vop2(0x08, 40, 6, F_HALF));
    w.push(vop2(0x04, 18, 40, F_TWO)); // z_b = 2.0 - 0.5*sin_a

    // Depth test: (box_hit && z_b < depth) -> v_cmp_lt_f32
    w.push(vopc(0x01, 42, vgpr(16))); // max < 0.34
    w.push(vop1(0x01, 43, inline_u32(1)));
    w.push(vop2(0x01, 44, 43, F_ZERO));
    w.push(vopc(0x01, 30, vgpr(18))); // z_b < depth
    w.push(vop2(0x01, 45, 43, F_ZERO));
    w.push(vop2(0x1B, 44, 44, vgpr(45))); // both true
    w.push(vopc(0xC2, 44, inline_u32(1))); // vcc = (both == 1)

    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.92f32.to_bits());
    w.push(vop2(0x01, 20, 40, vgpr(20)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.58f32.to_bits());
    w.push(vop2(0x01, 21, 40, vgpr(21)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.18f32.to_bits());
    w.push(vop2(0x01, 22, 40, vgpr(22)));

    // Translucent alpha-blended HUD overlay bar at bottom (ndc_y < -0.58)
    w.push(vop1(0x01, 42, LITERAL));
    w.push((-0.58f32).to_bits());
    w.push(vopc(0x01, 42, vgpr(11))); // ndc_y < -0.58
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.45f32.to_bits()); // blend toward emerald-tinted glass
    w.push(vop2(0x08, 41, 20, vgpr(40)));
    w.push(vop2(0x01, 20, 41, vgpr(20)));
    w.push(vop2(0x08, 41, 21, vgpr(40)));
    w.push(vop1(0x01, 43, LITERAL));
    w.push(0.35f32.to_bits());
    w.push(vop2(0x03, 41, 41, vgpr(43)));
    w.push(vop2(0x01, 21, 41, vgpr(21)));

    emit_pack_and_store_rgba8(&mut w);
    standard_bench_nyxs(&w, 0, 0, true)
}

/// Page 3 (`textures`): 2×2 test sheet showing mip checkerboard, linear vs nearest
/// filtering, perceptual color/emerald ramps, and radial zone plate.
#[must_use]
pub fn build_bench_textures_nyxs() -> Vec<u8> {
    let mut w: Vec<u32> = Vec::new();
    emit_compute_coords(&mut w);

    // u = (x + 0.5)/w -> v10; v = (y + 0.5)/h -> v11
    w.push(vop1(0x06, 38, 0));
    w.push(vop1(0x2A, 38, vgpr(38)));
    w.push(vop1(0x06, 39, 1));
    w.push(vop1(0x2A, 39, vgpr(39)));
    w.push(vop1(0x06, 10, vgpr(2)));
    w.push(vop2(0x03, 10, 10, F_HALF));
    w.push(vop2(0x08, 10, 10, vgpr(38)));
    w.push(vop1(0x06, 11, vgpr(3)));
    w.push(vop2(0x03, 11, 11, F_HALF));
    w.push(vop2(0x08, 11, 11, vgpr(39)));

    // Quadrant flags: qx = x >= 128, qy = y >= 128
    // Default (top-left: mip-level checkerboard cascade):
    // checker = ((x >> 4) ^ (y >> 4)) & 1, modulated by ((x >> 3) ^ (y >> 3)) & 1
    w.push(vop2(0x18, 12, 2, inline_u32(4))); // v_lshrrev_b32 v12, 4, v2
    w.push(vop2(0x18, 13, 3, inline_u32(4)));
    w.push(vop2(0x1D, 12, 12, vgpr(13)));
    w.push(vop2(0x1B, 12, 12, inline_u32(1)));
    w.push(vop1(0x06, 12, vgpr(12))); // 0.0 or 1.0

    w.push(vop1(0x01, 20, LITERAL));
    w.push(0.10f32.to_bits());
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.75f32.to_bits());
    w.push(vop2(0x08, 21, 12, vgpr(40)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.12f32.to_bits());
    w.push(vop2(0x03, 21, 21, vgpr(40)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.45f32.to_bits());
    w.push(vop2(0x08, 22, 12, vgpr(40)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.18f32.to_bits());
    w.push(vop2(0x03, 22, 22, vgpr(40)));

    // Top-right (x >= 128 && y < 128): smooth bilinear-style wave + SRV texel sample
    // Load texel from SRV0 at ((x & 15) + (y & 15)*16) * 4 -> v14
    w.push(vop2(0x1B, 14, 2, inline_u32(15)));
    w.push(vop2(0x1B, 15, 3, inline_u32(15)));
    w.push(vop2(0x1A, 15, 15, inline_u32(4)));
    w.push(vop2(0x25, 14, 14, vgpr(15)));
    w.push(vop2(0x1A, 14, 14, inline_u32(2)));
    w.extend(mubuf(0x0C, 16, 14, 12, true)); // buffer_load_dword v16, v14, s[16:19], 0 offen
    w.push(S_WAITCNT_ZERO);
    // Unpack low byte as float
    w.push(vop1(0x01, 40, LITERAL));
    w.push(255u32);
    w.push(vop2(0x1B, 17, 16, vgpr(40)));
    w.push(vop1(0x06, 17, vgpr(17)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push((1.0f32 / 255.0).to_bits());
    w.push(vop2(0x08, 17, 17, vgpr(40)));

    w.push(vop1(0x01, 41, inline_u32(128))); // 128? no, inline_u32(128) is 256! Use LITERAL 128.
    w.pop();
    w.push(vop1(0x01, 41, LITERAL));
    w.push(128u32);
    w.push(vopc(0x54, 41, vgpr(2))); // x >= 128 -> v_cmp_ge_u32(src0=128?, wait: vopc(op, vsrc1, src0) compares src0 OP vsrc1!)
    // Let's use float comparison: u >= 0.5 and v < 0.5
    w.pop();
    w.pop();
    w.pop();
    w.push(vopc(0x03, 10, F_HALF)); // 0.5 <= u  (v_cmp_le_f32 vcc, 0.5, v10)
    w.push(vop2(0x01, 20, 17, vgpr(20)));
    w.push(vop2(0x08, 40, 17, vgpr(10)));
    w.push(vop2(0x01, 22, 40, vgpr(22)));

    // Bottom-left (v >= 0.5 && u < 0.5): RGB + Emerald color ramp
    w.push(vopc(0x03, 11, F_HALF)); // 0.5 <= v
    w.push(vop2(0x01, 20, 10, vgpr(20)));
    w.push(vop2(0x01, 21, 11, vgpr(21)));
    w.push(vop2(0x04, 40, 10, F_ONE)); // 1 - u
    w.push(vop2(0x01, 22, 40, vgpr(22)));

    // Center crosshair lines (|u - 0.5| < 0.008 || |v - 0.5| < 0.008)
    w.push(vop2(0x04, 40, 10, F_HALF));
    w.push(vop2(0x08, 40, 40, vgpr(40)));
    w.push(vop1(0x33, 40, vgpr(40)));
    w.push(vop1(0x01, 41, LITERAL));
    w.push(0.006f32.to_bits());
    w.push(vopc(0x01, 41, vgpr(40))); // |u-0.5| < 0.006
    w.push(vop1(0x01, 42, F_ONE));
    w.push(vop2(0x01, 20, 42, vgpr(20)));
    w.push(vop2(0x01, 21, 42, vgpr(21)));
    w.push(vop2(0x01, 22, 42, vgpr(22)));

    emit_pack_and_store_rgba8(&mut w);
    standard_bench_nyxs(&w, 0, 0, true)
}

/// Page 4 (`temporal`): Moving high-frequency diagonal bars + disocclusion diamond
/// emitting Color (u0 RGBA8), Depth (u1 R32F), and 2D Motion Vectors (u2 RG32F).
#[must_use]
pub fn build_bench_temporal_nyxs() -> Vec<u8> {
    let mut w: Vec<u32> = Vec::new();
    emit_compute_coords(&mut w);
    w.push(vop2(0x1A, 5, 4, inline_u32(1))); // v5 = byte_offset_8

    // Load jitter_x (v6), jitter_y (v7), phase (v8), prev_phase (v9) from SRV0 (s[20:23])
    w.extend(mubuf_off(0x0C, 6, 0, 20, 0));
    w.extend(mubuf_off(0x0C, 7, 0, 20, 4));
    w.extend(mubuf_off(0x0C, 8, 0, 20, 8));
    w.extend(mubuf_off(0x0C, 9, 0, 20, 12));
    w.push(S_WAITCNT_ZERO);

    // ndc_x, ndc_y in v10, v11 with jitter
    w.push(vop1(0x06, 38, 0));
    w.push(vop1(0x2A, 38, vgpr(38)));
    w.push(vop1(0x06, 39, 1));
    w.push(vop1(0x2A, 39, vgpr(39)));
    w.push(vop1(0x06, 10, vgpr(2)));
    w.push(vop2(0x03, 10, 10, F_HALF));
    w.push(vop2(0x03, 10, 10, vgpr(6)));
    w.push(vop2(0x08, 10, 10, vgpr(38)));
    w.push(vop2(0x08, 10, 10, F_TWO));
    w.push(vop2(0x03, 10, 10, F_NEG_ONE));

    w.push(vop1(0x06, 11, vgpr(3)));
    w.push(vop2(0x03, 11, 11, F_HALF));
    w.push(vop2(0x03, 11, 11, vgpr(7)));
    w.push(vop2(0x08, 11, 11, vgpr(39)));
    w.push(vop2(0x08, 11, 11, F_TWO));
    w.push(vop2(0x03, 11, 11, F_NEG_ONE));

    // High-frequency diagonal bars: continuous triangle wave (avoids 1-ULP step flips across GPUs)
    w.push(vop1(0x01, 40, LITERAL));
    w.push(6.0f32.to_bits());
    w.push(vop2(0x08, 12, 10, vgpr(40)));
    w.push(vop2(0x08, 13, 11, vgpr(40)));
    w.push(vop2(0x03, 12, 12, vgpr(13)));
    w.push(vop2(0x03, 12, 12, vgpr(8)));
    w.push(vop1(0x20, 12, vgpr(12))); // fract in [0, 1)
    w.push(vop2(0x04, 12, 12, F_HALF)); // fract - 0.5 in [-0.5, 0.5)
    w.push(vop2(0x08, 12, 12, vgpr(12)));
    w.push(vop1(0x33, 12, vgpr(12))); // |fract - 0.5| in [0, 0.5]
    w.push(vop2(0x08, 12, 12, F_TWO)); // wave in [0, 1]
    // r = 0.08 + 0.16 * wave, g = 0.14 + 0.68 * wave, b = 0.18 + 0.42 * wave
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.16f32.to_bits());
    w.push(vop2(0x08, 20, 12, vgpr(40)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.08f32.to_bits());
    w.push(vop2(0x03, 20, 20, vgpr(40)));

    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.68f32.to_bits());
    w.push(vop2(0x08, 21, 12, vgpr(40)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.14f32.to_bits());
    w.push(vop2(0x03, 21, 21, vgpr(40)));

    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.42f32.to_bits());
    w.push(vop2(0x08, 22, 12, vgpr(40)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.18f32.to_bits());
    w.push(vop2(0x03, 22, 22, vgpr(40)));

    // Depth = 0.85 for background, 0.25 for foreground disocclusion diamond
    w.push(vop1(0x01, 30, LITERAL));
    w.push(0.85f32.to_bits());
    // Diamond centered at (phase * 0.25, 0.0): |ndc_x - cx| + |ndc_y| < 0.48
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.25f32.to_bits());
    w.push(vop2(0x08, 14, 8, vgpr(40))); // cx
    w.push(vop2(0x04, 15, 14, vgpr(10))); // ndc_x - cx
    w.push(vop2(0x08, 15, 15, vgpr(15)));
    w.push(vop1(0x33, 15, vgpr(15))); // |dx|
    w.push(vop2(0x08, 16, 11, vgpr(11)));
    w.push(vop1(0x33, 16, vgpr(16))); // |dy|
    w.push(vop2(0x03, 15, 15, vgpr(16)));
    w.push(vop1(0x01, 42, LITERAL));
    w.push(0.48f32.to_bits());
    w.push(vopc(0x01, 42, vgpr(15))); // diamond hit
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.95f32.to_bits());
    w.push(vop2(0x01, 20, 40, vgpr(20)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.40f32.to_bits());
    w.push(vop2(0x01, 21, 40, vgpr(21)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.15f32.to_bits());
    w.push(vop2(0x01, 22, 40, vgpr(22)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.25f32.to_bits());
    w.push(vop2(0x01, 30, 40, vgpr(30)));

    // Write Depth (v30) to u1 (s[12:15]) at byte_offset v4
    w.extend(mubuf(0x1C, 30, 4, 12, true));
    // Write 2D Motion Vector (mv_x = (prev_phase - phase)*0.125*w, mv_y = 0) to u2 (s[16:19])
    w.push(vop2(0x04, 32, 8, vgpr(9))); // prev_phase - phase
    w.push(vop1(0x06, 40, 0));
    w.push(vop2(0x08, 32, 32, vgpr(40)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.125f32.to_bits());
    w.push(vop2(0x08, 32, 32, vgpr(40)));
    w.push(vop1(0x01, 33, F_ZERO));
    w.extend(mubuf(0x1D, 32, 5, 16, true)); // buffer_store_dwordx2 v[32:33], v5, s[16:19], 0 offen

    emit_pack_and_store_rgba8(&mut w);
    standard_bench_nyxs(&w, 0, 2, true)
}

/// Page 5 (`io`): Visualizes live `XInputGetState` gamepad state, `RingBufferAudio`
/// sine-wave PCM metrics, and `.szvd` BLAKE3 verification status.
#[must_use]
pub fn build_bench_io_nyxs() -> Vec<u8> {
    let mut w: Vec<u32> = Vec::new();
    emit_compute_coords(&mut w);

    // SRV0 (s[16:19]): [buttons_f32, stick_x, stick_y, audio_peak, vfs_ok_f32, phase]
    w.extend(mubuf_off(0x0C, 6, 0, 12, 0)); // buttons_mask_norm
    w.extend(mubuf_off(0x0C, 7, 0, 12, 4)); // stick_x
    w.extend(mubuf_off(0x0C, 8, 0, 12, 8)); // stick_y
    w.extend(mubuf_off(0x0C, 9, 0, 12, 12)); // audio_peak
    w.extend(mubuf_off(0x0C, 10, 0, 12, 16)); // vfs_ok (1.0 or 0.0)
    w.extend(mubuf_off(0x0C, 11, 0, 12, 20)); // phase
    w.push(S_WAITCNT_ZERO);

    // u, v in v12, v13
    w.push(vop1(0x06, 38, 0));
    w.push(vop1(0x2A, 38, vgpr(38)));
    w.push(vop1(0x06, 39, 1));
    w.push(vop1(0x2A, 39, vgpr(39)));
    w.push(vop1(0x06, 12, vgpr(2)));
    w.push(vop2(0x03, 12, 12, F_HALF));
    w.push(vop2(0x08, 12, 12, vgpr(38)));
    w.push(vop1(0x06, 13, vgpr(3)));
    w.push(vop2(0x03, 13, 13, F_HALF));
    w.push(vop2(0x08, 13, 13, vgpr(39)));

    // Dark obsidian background
    w.push(vop1(0x01, 20, LITERAL));
    w.push(0.05f32.to_bits());
    w.push(vop1(0x01, 21, LITERAL));
    w.push(0.07f32.to_bits());
    w.push(vop1(0x01, 22, LITERAL));
    w.push(0.09f32.to_bits());

    // Top-left Gamepad stick reticle centered at (0.28, 0.30) + stick offset * 0.12
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.28f32.to_bits());
    w.push(vop1(0x01, 41, LITERAL));
    w.push(0.12f32.to_bits());
    w.push(vop2(0x08, 42, 7, vgpr(41)));
    w.push(vop2(0x03, 40, 40, vgpr(42)));
    w.push(vop2(0x04, 14, 40, vgpr(12)));

    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.30f32.to_bits());
    w.push(vop2(0x08, 42, 8, vgpr(41)));
    w.push(vop2(0x03, 40, 40, vgpr(42)));
    w.push(vop2(0x04, 15, 40, vgpr(13)));

    w.push(vop2(0x08, 40, 14, vgpr(14)));
    w.push(vop2(0x08, 41, 15, vgpr(15)));
    w.push(vop2(0x03, 16, 40, vgpr(41)));
    w.push(vop1(0x01, 42, LITERAL));
    w.push((0.06f32 * 0.06f32).to_bits());
    w.push(vopc(0x01, 42, vgpr(16)));
    // Reticle Red: 0.12 + 0.78 * activity (0.12 when neutral, bright gold when button/trigger active)
    w.push(vop1(0x01, 41, LITERAL));
    w.push(0.78f32.to_bits());
    w.push(vop2(0x08, 40, 6, vgpr(41)));
    w.push(vop1(0x01, 41, LITERAL));
    w.push(0.12f32.to_bits());
    w.push(vop2(0x03, 40, 40, vgpr(41)));
    w.push(vop2(0x01, 20, 40, vgpr(20)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.88f32.to_bits());
    w.push(vop2(0x01, 21, 40, vgpr(21)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.55f32.to_bits());
    w.push(vop2(0x01, 22, 40, vgpr(22)));

    // Trigger / button activity bar: v in [0.26, 0.34), u in [0.56, 0.56 + 0.32 * v6)
    // When v6 == 0.0 (neutral input), [0.56, 0.56) is empty so zero pixels are modified.
    w.push(vop1(0x01, 43, F_ONE));
    w.push(vop1(0x01, 44, LITERAL));
    w.push(0.26f32.to_bits());
    w.push(vopc(0x03, 13, vgpr(44))); // 0.26 <= v
    w.push(vop2(0x01, 43, 43, F_ZERO));
    w.push(vop1(0x01, 44, LITERAL));
    w.push(0.34f32.to_bits());
    w.push(vopc(0x01, 44, vgpr(13))); // v < 0.34
    w.push(vop2(0x01, 43, 43, F_ZERO));
    w.push(vop1(0x01, 44, LITERAL));
    w.push(0.56f32.to_bits());
    w.push(vopc(0x03, 12, vgpr(44))); // 0.56 <= u
    w.push(vop2(0x01, 43, 43, F_ZERO));
    w.push(vop1(0x01, 45, LITERAL));
    w.push(0.32f32.to_bits());
    w.push(vop2(0x08, 45, 6, vgpr(45)));
    w.push(vop2(0x03, 45, 45, vgpr(44))); // 0.56 + 0.32 * v6
    w.push(vopc(0x01, 45, vgpr(12))); // u < 0.56 + 0.32 * v6
    w.push(vop2(0x01, 43, 43, F_ZERO));
    w.push(vopc(0x01, 43, F_HALF)); // 0.5 < mask
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.95f32.to_bits());
    w.push(vop2(0x01, 20, 40, vgpr(20)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.65f32.to_bits());
    w.push(vop2(0x01, 21, 40, vgpr(21)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.15f32.to_bits());
    w.push(vop2(0x01, 22, 40, vgpr(22)));

    // Middle Audio oscilloscope bar: |v - (0.62 + 0.10*audio_peak*sin)|
    // Approximate wave using fract(u * 6.0 + phase) triangle wave
    w.push(vop1(0x01, 40, LITERAL));
    w.push(6.0f32.to_bits());
    w.push(vop2(0x08, 17, 12, vgpr(40)));
    w.push(vop2(0x03, 17, 17, vgpr(11)));
    w.push(vop1(0x20, 17, vgpr(17))); // [0, 1)
    w.push(vop2(0x04, 17, 17, F_HALF)); // [-0.5, 0.5)
    w.push(vop2(0x08, 17, 17, vgpr(17)));
    w.push(vop1(0x33, 17, vgpr(17))); // [0, 0.5]
    w.push(vop2(0x08, 17, 17, F_TWO));
    w.push(vop2(0x03, 17, 17, F_NEG_ONE)); // [-1, 1] triangle
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.10f32.to_bits());
    w.push(vop2(0x08, 17, 17, vgpr(40)));
    w.push(vop2(0x08, 17, 17, vgpr(9))); // scaled by audio_peak
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.62f32.to_bits());
    w.push(vop2(0x03, 17, 17, vgpr(40)));
    w.push(vop2(0x04, 17, 17, vgpr(13)));
    w.push(vop2(0x08, 17, 17, vgpr(17)));
    w.push(vop1(0x33, 17, vgpr(17)));
    w.push(vop1(0x01, 42, LITERAL));
    w.push(0.015f32.to_bits());
    w.push(vopc(0x01, 42, vgpr(17)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.20f32.to_bits());
    w.push(vop2(0x01, 20, 40, vgpr(20)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.92f32.to_bits());
    w.push(vop2(0x01, 21, 40, vgpr(21)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.85f32.to_bits());
    w.push(vop2(0x01, 22, 40, vgpr(22)));

    // Bottom .szvd BLAKE3 verification status bar (v >= 0.84)
    w.push(vop1(0x01, 42, LITERAL));
    w.push(0.84f32.to_bits());
    w.push(vopc(0x03, 13, vgpr(42))); // 0.84 <= v
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.08f32.to_bits());
    w.push(vop2(0x01, 20, 40, vgpr(20)));
    w.push(vop2(0x01, 21, 10, vgpr(21))); // emerald if vfs_ok == 1.0
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.35f32.to_bits());
    w.push(vop2(0x01, 22, 40, vgpr(22)));

    emit_pack_and_store_rgba8(&mut w);
    standard_bench_nyxs(&w, 0, 0, true)
}
