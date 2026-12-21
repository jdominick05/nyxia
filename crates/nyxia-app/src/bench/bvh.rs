use super::gfx10::{
    F_HALF, F_NEG_ONE, F_ONE, F_TWO, F_ZERO, LITERAL, S_WAITCNT_ZERO, emit_compute_coords,
    emit_pack_and_store_rgba8, inline_u32, mubuf_off, standard_bench_nyxs, vgpr, vop1, vop2, vopc,
};

/// Emit a ray-sphere intersection test gated on `aabb_hit` (`v36 == 1`),
/// `disc > 0.0`, `t_hit > 0.0`, and `t_hit < best_t` (`v37`), normalizing
/// `N = (P - S) * rsqrt(r^2)` and updating `best_t` and `(v20, v21, v22)`.
fn emit_bvh_sphere_test(w: &mut Vec<u32>, srv_offset: u32, albedo: [f32; 3]) {
    w.extend(mubuf_off(0x0C, 6, 0, 12, srv_offset));
    w.extend(mubuf_off(0x0C, 7, 0, 12, srv_offset + 4));
    w.extend(mubuf_off(0x0C, 8, 0, 12, srv_offset + 8));
    w.extend(mubuf_off(0x0C, 9, 0, 12, srv_offset + 12));
    w.push(S_WAITCNT_ZERO);

    // OC = O - S = (-sx, 0.55 - sy, 2.8 - sz) -> (v24, v25, v26)
    w.push(vop2(0x08, 24, 6, F_NEG_ONE));
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.55f32.to_bits());
    w.push(vop2(0x04, 25, 7, vgpr(40)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push(2.8f32.to_bits());
    w.push(vop2(0x04, 26, 8, vgpr(40)));

    // b = dot(OC, D) -> v27; c = dot(OC, OC) - r^2 -> v28; disc = b^2 - c -> v29
    w.push(vop2(0x08, 27, 24, vgpr(12)));
    w.push(vop2(0x08, 40, 25, vgpr(13)));
    w.push(vop2(0x03, 27, 27, vgpr(40)));
    w.push(vop2(0x08, 40, 26, vgpr(14)));
    w.push(vop2(0x03, 27, 27, vgpr(40)));

    w.push(vop2(0x08, 28, 24, vgpr(24)));
    w.push(vop2(0x08, 40, 25, vgpr(25)));
    w.push(vop2(0x03, 28, 28, vgpr(40)));
    w.push(vop2(0x08, 40, 26, vgpr(26)));
    w.push(vop2(0x03, 28, 28, vgpr(40)));
    w.push(vop2(0x04, 28, 9, vgpr(28)));

    w.push(vop2(0x08, 29, 27, vgpr(27)));
    w.push(vop2(0x04, 29, 28, vgpr(29))); // disc

    // t_hit = -b - sqrt(max(0.0, disc)) -> v41
    w.push(vop2(0x10, 40, 29, F_ZERO));
    w.push(vop1(0x33, 40, vgpr(40)));
    w.push(vop2(0x08, 41, 27, F_NEG_ONE));
    w.push(vop2(0x04, 41, 40, vgpr(41)));

    // Normalized normal N = ((O + t*D) - S) * rsqrt(r^2)
    w.push(vop1(0x2E, 40, vgpr(9))); // inv_r = v_rsq_f32(r^2)
    w.push(vop2(0x08, 42, 41, vgpr(12)));
    w.push(vop2(0x03, 42, 42, vgpr(24)));
    w.push(vop2(0x08, 42, 42, vgpr(40))); // Nx
    w.push(vop2(0x08, 43, 41, vgpr(13)));
    w.push(vop2(0x03, 43, 43, vgpr(25)));
    w.push(vop2(0x08, 43, 43, vgpr(40))); // Ny
    w.push(vop2(0x08, 44, 41, vgpr(14)));
    w.push(vop2(0x03, 44, 44, vgpr(26)));
    w.push(vop2(0x08, 44, 44, vgpr(40))); // Nz

    // luma = max(0.18, Nx*0.45 + Ny*0.75 + Nz*0.50) -> v42
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.45f32.to_bits());
    w.push(vop2(0x08, 42, 42, vgpr(40)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.75f32.to_bits());
    w.push(vop2(0x08, 43, 43, vgpr(40)));
    w.push(vop2(0x03, 42, 42, vgpr(43)));
    w.push(vop2(0x08, 44, 44, F_HALF));
    w.push(vop2(0x03, 42, 42, vgpr(44)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.18f32.to_bits());
    w.push(vop2(0x10, 42, 42, vgpr(40)));

    // hit_mask (v45) = (aabb_hit == 1) & (disc > 0) & (t_hit > 0) & (t_hit < best_t)
    w.push(vop1(0x01, 43, inline_u32(1)));
    w.push(vop1(0x01, 45, inline_u32(0)));
    w.push(vopc(0x01, 29, F_ZERO)); // 0 < disc
    w.push(vop2(0x01, 45, 43, vgpr(45)));
    w.push(vop2(0x1B, 45, 45, vgpr(36))); // & aabb_hit

    w.push(vopc(0x01, 41, F_ZERO)); // 0 < t_hit
    w.push(vop2(0x01, 44, 43, F_ZERO));
    w.push(vop2(0x1B, 45, 45, vgpr(44)));

    w.push(vopc(0x01, 37, vgpr(41))); // t_hit < best_t (src0=v41 < vsrc1=v37)
    w.push(vop2(0x01, 44, 43, F_ZERO));
    w.push(vop2(0x1B, 45, 45, vgpr(44)));

    w.push(vopc(0xC2, 45, inline_u32(1))); // vcc = (hit_mask == 1)
    w.push(vop2(0x01, 37, 41, vgpr(37))); // update best_t

    for (dst, ch) in [(20u32, albedo[0]), (21, albedo[1]), (22, albedo[2])] {
        w.push(vop1(0x01, 40, LITERAL));
        w.push(ch.to_bits());
        w.push(vop2(0x08, 43, 42, vgpr(40)));
        w.push(vop2(0x01, dst, 43, vgpr(dst)));
    }
}

/// Page 6 (`bvh-rt`): Clean-room GFX10.3 Compute BVH Ray Tracer traversing a
/// compact AABB BVH + ray-sphere & ground-plane intersections with nearest-hit
/// depth ordering and normalized surface shading.
#[must_use]
pub fn build_bench_bvh_rt_nyxs() -> Vec<u8> {
    let mut w: Vec<u32> = Vec::new();
    emit_compute_coords(&mut w);

    // Load BVH / camera uniforms from SRV0 (s[16:19]):
    // 0: s0_x, 4: s0_y, 8: s0_z, 12: s0_r2,
    // 16: s1_x, 20: s1_y, 24: s1_z, 28: s1_r2,
    // 32: aabb_min_x, 36: aabb_min_y, 40: aabb_min_z,
    // 44: aabb_max_x, 48: aabb_max_y, 52: aabb_max_z,
    // 56: light_x, 60: light_y, 64: light_z
    w.extend(mubuf_off(0x0C, 6, 0, 12, 0));
    w.extend(mubuf_off(0x0C, 7, 0, 12, 4));
    w.extend(mubuf_off(0x0C, 8, 0, 12, 8));
    w.extend(mubuf_off(0x0C, 9, 0, 12, 12));
    w.push(S_WAITCNT_ZERO);

    // ndc_x, ndc_y -> v10, v11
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

    // Ray origin O = (0, 0.55, 2.8); dir D = normalize(ndc_x*0.58, ndc_y*0.58 - 0.14, -1.0)
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.58f32.to_bits());
    w.push(vop2(0x08, 12, 10, vgpr(40)));
    w.push(vop2(0x08, 13, 11, vgpr(40)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push((-0.14f32).to_bits());
    w.push(vop2(0x03, 13, 13, vgpr(40)));
    w.push(vop1(0x01, 14, F_NEG_ONE));

    // Normalize D -> (v12, v13, v14)
    w.push(vop2(0x08, 40, 12, vgpr(12)));
    w.push(vop2(0x08, 41, 13, vgpr(13)));
    w.push(vop2(0x03, 40, 40, vgpr(41)));
    w.push(vop2(0x08, 41, 14, vgpr(14)));
    w.push(vop2(0x03, 40, 40, vgpr(41)));
    w.push(vop1(0x2E, 40, vgpr(40))); // v_rsq_f32
    w.push(vop2(0x08, 12, 12, vgpr(40)));
    w.push(vop2(0x08, 13, 13, vgpr(40)));
    w.push(vop2(0x08, 14, 14, vgpr(40)));

    // Sky gradient in v20..v22: t_sky = clamp(D.y*0.5 + 0.5, 0, 1)
    w.push(vop2(0x08, 40, 13, F_HALF));
    w.push(vop2(0x03, 40, 40, F_HALF));
    w.push(vop2(0x10, 40, 40, F_ZERO));
    w.push(vop2(0x0F, 40, 40, F_ONE));
    w.push(vop1(0x01, 41, LITERAL));
    w.push(0.05f32.to_bits());
    w.push(vop2(0x08, 20, 40, vgpr(41)));
    w.push(vop1(0x01, 41, LITERAL));
    w.push(0.20f32.to_bits());
    w.push(vop2(0x08, 21, 40, vgpr(41)));
    w.push(vop1(0x01, 41, LITERAL));
    w.push(0.06f32.to_bits());
    w.push(vop2(0x03, 21, 21, vgpr(41)));
    w.push(vop1(0x01, 41, LITERAL));
    w.push(0.28f32.to_bits());
    w.push(vop2(0x08, 22, 40, vgpr(41)));
    w.push(vop1(0x01, 41, LITERAL));
    w.push(0.10f32.to_bits());
    w.push(vop2(0x03, 22, 22, vgpr(41)));

    // Floor plane y = -0.65: t_floor = (-0.65 - 0.55) / D.y = -1.20 / D.y (valid when D.y < -0.02)
    w.push(vop1(0x01, 40, LITERAL));
    w.push((-0.02f32).to_bits());
    w.push(vopc(0x01, 40, vgpr(13))); // D.y < -0.02 -> vcc
    w.push(vop1(0x2A, 41, vgpr(13))); // 1/D.y
    w.push(vop1(0x01, 42, LITERAL));
    w.push((-1.20f32).to_bits());
    w.push(vop2(0x08, 15, 41, vgpr(42))); // t_floor
    // Floor hit point fx = O.x + t*D.x, fz = O.z + t*D.z (O.x=0, O.z=2.8)
    w.push(vop2(0x08, 16, 15, vgpr(12)));
    w.push(vop2(0x08, 17, 15, vgpr(14)));
    w.push(vop1(0x01, 42, LITERAL));
    w.push(2.8f32.to_bits());
    w.push(vop2(0x03, 17, 17, vgpr(42)));
    // Checkerboard: fract(fx*0.5) < 0.5 ^ fract(fz*0.5) < 0.5
    w.push(vop2(0x08, 43, 16, F_HALF));
    w.push(vop1(0x20, 43, vgpr(43)));
    w.push(vop2(0x08, 44, 17, F_HALF));
    w.push(vop1(0x20, 44, vgpr(44)));
    w.push(vop2(0x04, 43, 43, F_HALF));
    w.push(vop2(0x04, 44, 44, F_HALF));
    w.push(vop2(0x08, 43, 43, vgpr(44))); // >0 same sign, <0 opposite sign
    // Fade with distance: atten = 1 / (1 + 0.04 * t_floor)
    w.push(vop1(0x01, 42, LITERAL));
    w.push(0.04f32.to_bits());
    w.push(vop2(0x08, 45, 15, vgpr(42)));
    w.push(vop2(0x03, 45, 45, F_ONE));
    w.push(vop1(0x2A, 45, vgpr(45)));
    // Floor color: 0.08 or 0.22
    w.push(vopc(0x04, 43, F_ZERO)); // 0.0 > product => product < 0
    w.push(vop1(0x01, 41, LITERAL));
    w.push(0.24f32.to_bits());
    w.push(vop1(0x01, 42, LITERAL));
    w.push(0.08f32.to_bits());
    w.push(vop2(0x01, 43, 42, vgpr(41))); // checker intensity
    w.push(vop2(0x08, 43, 43, vgpr(45)));
    // Apply floor if D.y < -0.02
    w.push(vopc(0x01, 40, vgpr(13))); // re-evaluate D.y < -0.02 (v40 still -0.02)
    w.push(vop2(0x01, 20, 43, vgpr(20)));
    w.push(vop2(0x08, 44, 43, F_HALF));
    w.push(vop2(0x03, 44, 43, vgpr(44))); // 1.5x green
    w.push(vop2(0x01, 21, 44, vgpr(21)));
    w.push(vop2(0x01, 22, 43, vgpr(22)));

    // Ray-AABB BVH slab test for root BVH node (aabb_min in 32..40, aabb_max in 44..52)
    w.extend(mubuf_off(0x0C, 30, 0, 12, 32)); // min_x
    w.extend(mubuf_off(0x0C, 31, 0, 12, 36)); // min_y
    w.extend(mubuf_off(0x0C, 32, 0, 12, 40)); // min_z
    w.extend(mubuf_off(0x0C, 33, 0, 12, 44)); // max_x
    w.extend(mubuf_off(0x0C, 34, 0, 12, 48)); // max_y
    w.extend(mubuf_off(0x0C, 35, 0, 12, 52)); // max_z
    w.push(S_WAITCNT_ZERO);

    // Initialize tmin = 0.0 (v24), tmax = 1000.0 (v25), best_t = 1000.0 (v37)
    w.push(vop1(0x01, 24, F_ZERO));
    w.push(vop1(0x01, 25, LITERAL));
    w.push(1000.0f32.to_bits());
    w.push(vop1(0x01, 37, vgpr(25)));

    // Slab test across X (origin=0.0), Y (origin=0.55), Z (origin=2.8)
    let axes = [
        (30u32, 33u32, 12u32, 0.0f32),
        (31, 34, 13, 0.55f32),
        (32, 35, 14, 2.8f32),
    ];
    for (min_r, max_r, dir_r, origin_val) in axes {
        w.push(vop1(0x2A, 40, vgpr(dir_r))); // inv_d = 1 / D_axis
        w.push(vop1(0x01, 41, LITERAL));
        w.push(origin_val.to_bits());
        w.push(vop2(0x04, 42, 41, vgpr(min_r))); // min - origin
        w.push(vop2(0x08, 42, 42, vgpr(40))); // t0
        w.push(vop2(0x04, 43, 41, vgpr(max_r))); // max - origin
        w.push(vop2(0x08, 43, 43, vgpr(40))); // t1
        w.push(vop2(0x0F, 44, 42, vgpr(43))); // min(t0, t1)
        w.push(vop2(0x10, 45, 42, vgpr(43))); // max(t0, t1)
        w.push(vop2(0x10, 24, 24, vgpr(44))); // tmin = max(tmin, min(t0, t1))
        w.push(vop2(0x0F, 25, 25, vgpr(45))); // tmax = min(tmax, max(t0, t1))
    }

    // aabb_hit (v36) = (tmax >= tmin) ? 1 : 0
    w.push(vop1(0x01, 40, inline_u32(1)));
    w.push(vop1(0x01, 36, inline_u32(0)));
    w.push(vopc(0x03, 25, vgpr(24))); // tmin <= tmax -> vcc
    w.push(vop2(0x01, 36, 40, vgpr(36)));

    // Traverse leaf spheres inside BVH node with nearest-hit ordering & normalized normals
    emit_bvh_sphere_test(&mut w, 0, [0.22, 0.95, 0.70]);
    emit_bvh_sphere_test(&mut w, 16, [0.85, 0.70, 0.35]);

    emit_pack_and_store_rgba8(&mut w);
    standard_bench_nyxs(&w, 0, 0, true)
}
