//! Clean-room 3D rotating-geometry GFX10.3 temporal homebrew demo.
//!
//! Renders a shaded 3D rotating cube over a perspective floor grid at internal
//! render resolution using a hand-assembled GFX10.3 compute shader compiled via
//! `gfx10-spv` and executed on Gantry `VkHost`. Emits Color (RGBA8), Depth
//! (R32F), and 2D screen-space Motion Vectors (RG32F) with Halton(2, 3)
//! sub-pixel jitter, then feeds them through [`crate::upscale::TemporalUpscaler`] to produce
//! the final display-resolution frame.

use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context as AnyhowContext, Result, anyhow, ensure};
use gantry_host::context::{Context as GantryContext, validation_errors};
use gantry_host::vkhost::VkHost;
use gantry_host_api::HostGpu;
use gantry_host_api::command::{
    Barrier, BufferCopy, BufferRange, CommandListKind, DispatchArgs, RootConstants, RootDescriptor,
    SubmitDesc,
};
use gantry_host_api::pipeline::{
    ComputePipelineDesc, RootParameter, RootSignatureDesc, ShaderCode, ShaderDesc, ShaderStage,
};
use gantry_host_api::resource::{BufferDesc, BufferUsage, MemoryClass, ResourceState};
use nyxia_d3d12::shader::{
    NyxsInput, NyxsInputKind, NyxsRootShape, NyxsSgprBinding, NyxsShaderPackage, ShaderCache,
};
use nyxia_d3d12::{FrameSink, PresentedFrame};
use nyxia_os::{GamepadState, VirtualInput, default_clock};
use nyxia_vfs::{LayeredVfs, SzvdOptions, SzvdReader, SzvdWriter, TitleVfs};

use crate::runtime::{DEMO_HEIGHT, DEMO_WIDTH, RuntimeState};
use crate::upscale::{
    FrameCapMode, Halton23, TemporalInputs, UpscalerBackend, UpscalerQuality, create_upscaler,
};

const NULL_SOFFSET: u32 = gfx10_spv::gfx10::NULL as u32;
const LITERAL: u32 = 255;
const S_WAITCNT_ZERO: u32 = 0xBF8C_0000;

/// Inline float constant codes in GFX10.3 (`0.5`, `1.0`, `-1.0`, `2.0`, `0.0`).
const F_ZERO: u32 = 128; // 0
const F_HALF: u32 = 240; // 0.5
const F_ONE: u32 = 242; // 1.0
const F_NEG_ONE: u32 = 243; // -1.0
const F_TWO: u32 = 244; // 2.0

#[inline]
const fn vgpr(n: u32) -> u32 {
    256 + n
}

#[inline]
const fn inline_u32(val: u32) -> u32 {
    128 + val
}

const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
    0x7E00_0000 | (vdst << 17) | (op << 9) | src0
}

const fn vop2(op: u32, vdst: u32, vsrc1: u32, src0: u32) -> u32 {
    (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0
}

const fn vopc(op: u32, vsrc1: u32, src0: u32) -> u32 {
    0x7C00_0000 | (op << 17) | (vsrc1 << 9) | src0
}

const fn mubuf(opcode: u32, vdata: u32, vaddr: u32, srsrc_base: u32, offen: bool) -> [u32; 2] {
    let w0 = 0xE000_0000 | (opcode << 18) | if offen { 1 << 12 } else { 0 };
    let w1 = (NULL_SOFFSET << 24) | ((srsrc_base / 4) << 16) | (vdata << 8) | vaddr;
    [w0, w1]
}

const fn mubuf_off(opcode: u32, vdata: u32, vaddr: u32, srsrc_base: u32, offset: u32) -> [u32; 2] {
    let w0 = 0xE000_0000 | (opcode << 18) | (offset & 0x0FFF);
    let w1 = (NULL_SOFFSET << 24) | ((srsrc_base / 4) << 16) | (vdata << 8) | vaddr;
    [w0, w1]
}

/// Uniform buffer layout passed to the 3D GFX10.3 compute shader (`108` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct Uniforms3d {
    jitter_x: f32,
    jitter_y: f32,
    inv_rot: [f32; 9],
    prev_rot: [f32; 9],
    cam_x: f32,
    cam_y: f32,
    cam_z: f32,
    tan_half_fov: f32,
    floor_y: f32,
    cube_half: f32,
    cam_pitch_tan: f32,
}

fn mat3_rot_yx(yaw: f32, pitch: f32) -> [f32; 9] {
    let (sy, cy) = yaw.sin_cos();
    let (sp, cp) = pitch.sin_cos();
    // R = Ry(yaw) * Rx(pitch)
    [cy, sy * sp, sy * cp, 0.0, cp, -sp, -sy, cy * sp, cy * cp]
}

fn mat3_transpose(m: [f32; 9]) -> [f32; 9] {
    [m[0], m[3], m[6], m[1], m[4], m[7], m[2], m[5], m[8]]
}

fn pod_slice<T>(v: &T) -> &[u8] {
    // SAFETY: `T` is `#[repr(C)]` POD with no uninitialized padding.
    unsafe { std::slice::from_raw_parts((v as *const T).cast::<u8>(), size_of::<T>()) }
}

/// Emit `vdst = a_vgpr * b_vgpr + c_src0`. `a_vgpr` and `b_vgpr` are raw VGPR indices (`0..255`).
fn emit_madd(w: &mut Vec<u32>, vdst: u32, a_vgpr: u32, b_vgpr: u32, c_src0: u32) {
    w.push(vop2(0x08, vdst, b_vgpr, vgpr(a_vgpr))); // v_mul_f32 vdst, a, b
    w.push(vop2(0x03, vdst, vdst, c_src0)); // v_add_f32 vdst, c, vdst
}

/// Emit `vdst = M * V` where `M` is 9 floats at `srv_byte_off` in `s[16:19]`
/// and `V` is raw VGPR indices `(vx, vy, vz)`. Uses `v40..v41` as scratch.
#[allow(clippy::too_many_arguments)]
fn emit_mat3_mul(
    w: &mut Vec<u32>,
    srv_byte_off: u32,
    vx: u32,
    vy: u32,
    vz: u32,
    ox: u32,
    oy: u32,
    oz: u32,
    transpose: bool,
) {
    let idx = |r: usize, c: usize| -> u32 {
        let i = if transpose { c * 3 + r } else { r * 3 + c };
        srv_byte_off + (i as u32) * 4
    };
    let rows = [ox, oy, oz];
    for (r, &dst) in rows.iter().enumerate() {
        w.extend(mubuf_off(0x0C, 40, 0, 16, idx(r, 0))); // m0
        w.push(S_WAITCNT_ZERO);
        w.push(vop2(0x08, dst, vx, vgpr(40)));
        w.extend(mubuf_off(0x0C, 40, 0, 16, idx(r, 1))); // m1
        w.push(S_WAITCNT_ZERO);
        w.push(vop2(0x08, 41, vy, vgpr(40)));
        w.push(vop2(0x03, dst, dst, vgpr(41)));
        w.extend(mubuf_off(0x0C, 40, 0, 16, idx(r, 2))); // m2
        w.push(S_WAITCNT_ZERO);
        w.push(vop2(0x08, 41, vz, vgpr(40)));
        w.push(vop2(0x03, dst, dst, vgpr(41)));
    }
}

fn emit_mov_f32_lit(w: &mut Vec<u32>, vdst: u32, val: f32) {
    w.push(vop1(0x01, vdst, LITERAL));
    w.push(val.to_bits());
}

/// Clean-room hand-assembled GFX10.3 compute shader rendering a shaded 3D
/// rotating cube over a perspective floor grid and emitting Color (RGBA8),
/// Depth (R32F), and 2D screen-space Motion Vectors (RG32F).
pub fn build_homebrew_3d_compute_nyxs() -> Vec<u8> {
    let mut w: Vec<u32> = Vec::new();

    // v2 = x = (s2 << 3) | v0; v3 = y = (s3 << 3) | v1
    w.push(vop1(0x01, 2, 2)); // v_mov_b32 v2, s2
    w.push(vop2(0x1A, 2, 2, inline_u32(3)));
    w.push(vop2(0x1C, 2, 2, vgpr(0)));

    w.push(vop1(0x01, 3, 3)); // v_mov_b32 v3, s3
    w.push(vop2(0x1A, 3, 3, inline_u32(3)));
    w.push(vop2(0x1C, 3, 3, vgpr(1)));

    // Clamp out-of-bounds threads (x >= s0 || y >= s1) into valid range.
    w.push(vop1(0x01, 40, inline_u32(1))); // v40 = 1
    w.push(vop2(0x26, 40, 40, 0)); // v40 = s0 - 1
    w.push(vop2(0x13, 2, 2, vgpr(40))); // v_min_u32 v2, v2, v40
    w.push(vop1(0x01, 40, inline_u32(1))); // v40 = 1
    w.push(vop2(0x26, 40, 40, 1)); // v40 = s1 - 1
    w.push(vop2(0x13, 3, 3, vgpr(40))); // v_min_u32 v3, v3, v40

    // v4 = byte_offset_4 = (y * s0 + x) * 4; v5 = byte_offset_8 = v4 << 1
    w.push(vop2(0x25, 4, 3, inline_u32(0))); // wait: need v_mul_lo_u32 or float mul!
    w.pop();
    w.push(vop1(0x06, 4, vgpr(3))); // v_cvt_f32_u32 v4, v3 (y)
    w.push(vop1(0x06, 5, 0)); // v_cvt_f32_u32 v5, s0 (render_w)
    w.push(vop2(0x08, 4, 4, vgpr(5))); // y * render_w
    w.push(vop1(0x06, 5, vgpr(2))); // x as f32
    w.push(vop2(0x03, 4, 4, vgpr(5))); // y * render_w + x
    w.push(vop1(0x07, 4, vgpr(4))); // v_cvt_u32_f32 v4, v4
    w.push(vop2(0x1A, 4, 4, inline_u32(2))); // * 4
    w.push(vop2(0x1A, 5, 4, inline_u32(1))); // * 8

    // Load jitter_x (v6), jitter_y (v7) from SRV0 (s[16:19])
    w.extend(mubuf_off(0x0C, 6, 0, 16, 0));
    w.extend(mubuf_off(0x0C, 7, 0, 16, 4));
    w.push(S_WAITCNT_ZERO);

    // v8 = curr_px_x = f32(x) + 0.5 + jitter_x
    // v9 = curr_px_y = f32(y) + 0.5 + jitter_y
    w.push(vop1(0x06, 8, vgpr(2)));
    w.push(vop2(0x03, 8, 8, F_HALF));
    w.push(vop2(0x03, 8, 8, vgpr(6)));

    w.push(vop1(0x06, 9, vgpr(3)));
    w.push(vop2(0x03, 9, 9, F_HALF));
    w.push(vop2(0x03, 9, 9, vgpr(7)));

    // v38 = 1.0 / f32(render_w), v39 = 1.0 / f32(render_h)
    w.push(vop1(0x06, 38, 0));
    w.push(vop1(0x2A, 38, vgpr(38)));
    w.push(vop1(0x06, 39, 1));
    w.push(vop1(0x2A, 39, vgpr(39)));

    // v10 = ndc_x = (curr_px_x * inv_w) * 2.0 - 1.0
    // v11 = ndc_y = (curr_px_y * inv_h) * 2.0 - 1.0
    w.push(vop2(0x08, 10, 8, vgpr(38)));
    w.push(vop2(0x08, 10, 10, F_TWO));
    w.push(vop2(0x03, 10, 10, F_NEG_ONE));

    w.push(vop2(0x08, 11, 9, vgpr(39)));
    w.push(vop2(0x08, 11, 11, F_TWO));
    w.push(vop2(0x03, 11, 11, F_NEG_ONE));

    // Load tan_half_fov (v43), cam_pitch_tan (v44)
    w.extend(mubuf_off(0x0C, 43, 0, 16, 92));
    w.extend(mubuf_off(0x0C, 44, 0, 16, 104));
    w.push(S_WAITCNT_ZERO);

    // aspect = f32(render_w) * inv_h -> v45
    w.push(vop1(0x06, 45, 0));
    w.push(vop2(0x08, 45, 45, vgpr(39)));

    // Ray dir D = (v12, v13, v14):
    // v12 = ndc_x * tan_half_fov * aspect
    w.push(vop2(0x08, 12, 10, vgpr(43)));
    w.push(vop2(0x08, 12, 12, vgpr(45)));
    // v13 = -ndc_y * tan_half_fov + cam_pitch_tan
    w.push(vop2(0x08, 13, 11, vgpr(43)));
    w.push(vop2(0x08, 13, 13, F_NEG_ONE));
    w.push(vop2(0x03, 13, 13, vgpr(44)));
    // v14 = -1.0
    w.push(vop1(0x01, 14, F_NEG_ONE));

    // Normalize D: inv_len = v_rsq_f32(v12^2 + v13^2 + v14^2)
    w.push(vop2(0x08, 40, 12, vgpr(12)));
    w.push(vop2(0x08, 41, 13, vgpr(13)));
    w.push(vop2(0x03, 40, 40, vgpr(41)));
    w.push(vop2(0x08, 41, 14, vgpr(14)));
    w.push(vop2(0x03, 40, 40, vgpr(41)));
    w.push(vop1(0x2E, 40, vgpr(40))); // v_rsq_f32
    w.push(vop2(0x08, 12, 12, vgpr(40)));
    w.push(vop2(0x08, 13, 13, vgpr(40)));
    w.push(vop2(0x08, 14, 14, vgpr(40)));

    // Load camera origin O = (v46, v47, v48)
    w.extend(mubuf_off(0x0C, 46, 0, 16, 80));
    w.extend(mubuf_off(0x0C, 47, 0, 16, 84));
    w.extend(mubuf_off(0x0C, 48, 0, 16, 88));
    w.push(S_WAITCNT_ZERO);

    // O_obj = inv_rot * O -> (v15, v16, v17)
    emit_mat3_mul(&mut w, 8, 46, 47, 48, 15, 16, 17, false);
    // D_obj = inv_rot * D -> (v18, v19, v20)
    emit_mat3_mul(&mut w, 8, 12, 13, 14, 18, 19, 20, false);

    // Slab intersection against [-cube_half, cube_half]^3:
    // Load cube_half -> v49; neg_h -> v50
    w.extend(mubuf_off(0x0C, 49, 0, 16, 100));
    w.push(S_WAITCNT_ZERO);
    w.push(vop2(0x08, 50, 49, F_NEG_ONE));

    // v21 = tmin (-1e10), v22 = tmax (1e10), v23 = hit_axis (0/1/2), v24 = hit_sign (f32)
    emit_mov_f32_lit(&mut w, 21, -1.0e10);
    emit_mov_f32_lit(&mut w, 22, 1.0e10);
    w.push(vop1(0x01, 23, inline_u32(0)));
    w.push(vop1(0x01, 24, F_ONE));

    for (axis, (o_reg, d_reg)) in [(15u32, 18u32), (16, 19), (17, 20)].iter().enumerate() {
        // v40 = inv_d = v_rcp_f32(d_reg)
        w.push(vop1(0x2A, 40, vgpr(*d_reg)));
        // t0 = (-h - o) * inv_d -> v41; t1 = (h - o) * inv_d -> v42
        w.push(vop2(0x04, 41, o_reg.to_owned(), vgpr(50))); // v_sub_f32 v41, v50, o
        w.push(vop2(0x08, 41, 41, vgpr(40)));
        w.push(vop2(0x04, 42, o_reg.to_owned(), vgpr(49))); // v_sub_f32 v42, v49, o
        w.push(vop2(0x08, 42, 42, vgpr(40)));

        // t_near = min(t0, t1) -> v51; t_far = max(t0, t1) -> v52
        w.push(vop2(0x0F, 51, 42, vgpr(41)));
        w.push(vop2(0x10, 52, 42, vgpr(41)));

        // tmax = min(tmax, t_far)
        w.push(vop2(0x0F, 22, 22, vgpr(52)));

        // If t_near > tmin: vcc = (tmin < t_near) => v_cmp_lt_f32(0x01, t_near, tmin)
        // Wait: VOPC checks (src0 < vsrc1), so v_cmp_lt_f32(0x01, v51, vgpr(21)) checks v21 < v51!
        w.push(vopc(0x01, 51, vgpr(21)));
        w.push(vop2(0x01, 21, 51, vgpr(21))); // tmin = vcc ? t_near : tmin
        w.push(vop1(0x01, 40, inline_u32(axis as u32)));
        w.push(vop2(0x01, 23, 40, vgpr(23))); // hit_axis = vcc ? axis : hit_axis
        // sign = (d_reg < 0) ? 1.0 : -1.0 -> v40, then cndmask into v24 using saved vcc?
        // Actually compute sign for this axis into v40, then update v24 with same tmin==t_near!
        // Save vcc_lo in s4? We can just re-compare tmin == t_near or do it before updating tmin:
        // Wait: we already updated tmin = v51 if vcc, so let's compute axis_sign into v40 first:
    }
    // Wait: let's compute hit_sign cleanly right after the loop from hit_axis + D_obj!
    // If hit_axis == 0 -> d = v18; if 1 -> d = v19; if 2 -> d = v20.
    w.push(vop1(0x01, 40, vgpr(18)));
    w.push(vopc(0xCA, 23, inline_u32(1))); // hit_axis == 1
    w.push(vop2(0x01, 40, 19, vgpr(40)));
    w.push(vopc(0xCA, 23, inline_u32(2))); // hit_axis == 2
    w.push(vop2(0x01, 40, 20, vgpr(40)));
    // hit_sign = (v40 < 0.0) ? 1.0 : -1.0
    w.push(vopc(0x01, 40, F_ZERO)); // 0.0 < v40 => v40 > 0
    w.push(vop1(0x01, 41, F_ONE));
    w.push(vop1(0x01, 42, F_NEG_ONE));
    w.push(vop2(0x01, 24, 42, vgpr(41))); // vcc (v40 > 0) ? -1.0 : 1.0

    // hit_cube (v25: 0 or 1): tmax > max(tmin, 0.0)
    w.push(vop2(0x10, 40, 21, F_ZERO)); // max(tmin, 0.0)
    w.push(vopc(0x01, 22, vgpr(40))); // v40 < tmax => tmax > max(tmin, 0.0)
    w.push(vop1(0x01, 41, inline_u32(0)));
    w.push(vop1(0x01, 42, inline_u32(1)));
    w.push(vop2(0x01, 25, 42, vgpr(41)));

    // Floor intersection: t_floor = (floor_y - cam_y) / ray_dy -> v26
    w.extend(mubuf_off(0x0C, 40, 0, 16, 96)); // floor_y
    w.push(S_WAITCNT_ZERO);
    w.push(vop2(0x04, 40, 47, vgpr(40))); // floor_y - cam_y
    w.push(vop1(0x2A, 41, vgpr(13))); // 1.0 / ray_dy
    w.push(vop2(0x08, 26, 40, vgpr(41)));

    // hit_floor (v27: 0 or 1): ray_dy < -0.001 && t_floor > 0.0 && (!hit_cube || t_floor < tmin)
    w.push(vop1(0x01, 41, inline_u32(0)));
    w.push(vop1(0x01, 42, inline_u32(1)));
    emit_mov_f32_lit(&mut w, 40, -0.001);
    w.push(vopc(0x01, 40, vgpr(13))); // ray_dy < -0.001 => v_cmp_lt_f32(ray_dy, -0.001)
    w.push(vop2(0x01, 27, 42, vgpr(41)));
    w.push(vopc(0x01, 26, F_ZERO)); // 0.0 < t_floor
    w.push(vop2(0x01, 40, 27, vgpr(41))); // and
    w.push(vop1(0x01, 27, vgpr(40)));
    // Check if cube hit is closer: if hit_cube == 1 && tmin < t_floor => hit_floor = 0
    w.push(vopc(0x01, 26, vgpr(21))); // tmin < t_floor
    w.push(vop2(0x01, 40, 41, vgpr(27))); // if tmin < t_floor, 0 else v27 (wait: only if hit_cube==1!)
    w.push(vopc(0xCA, 25, inline_u32(1))); // hit_cube == 1
    w.push(vop2(0x01, 27, 40, vgpr(27)));

    // =========================================================================
    // 1) Sky Color (v28=R, v29=G, v30=B in 0..255 f32), Depth (v31), MV (v32, v33)
    // =========================================================================
    // t_sky = clamp(0.5 - 0.5 * ndc_y, 0.0, 1.0) -> v40
    w.push(vop2(0x08, 40, 11, F_HALF));
    w.push(vop2(0x04, 40, 40, F_HALF)); // 0.5 - 0.5 * ndc_y
    w.push(vop2(0x10, 40, 40, F_ZERO));
    w.push(vop2(0x0F, 40, 40, F_ONE));
    // Sky R = 8 + 18 * (1 - t_sky), G = 14 + 28 * (1 - t_sky), B = 24 + 46 * (1 - t_sky)
    w.push(vop2(0x04, 41, 40, F_ONE)); // 1 - t_sky
    emit_mov_f32_lit(&mut w, 28, 18.0);
    emit_madd(&mut w, 28, 28, 41, F_ZERO);
    emit_mov_f32_lit(&mut w, 42, 8.0);
    w.push(vop2(0x03, 28, 28, vgpr(42)));

    emit_mov_f32_lit(&mut w, 29, 28.0);
    emit_madd(&mut w, 29, 29, 41, F_ZERO);
    emit_mov_f32_lit(&mut w, 42, 14.0);
    w.push(vop2(0x03, 29, 29, vgpr(42)));

    emit_mov_f32_lit(&mut w, 30, 46.0);
    emit_madd(&mut w, 30, 30, 41, F_ZERO);
    emit_mov_f32_lit(&mut w, 42, 24.0);
    w.push(vop2(0x03, 30, 30, vgpr(42)));

    w.push(vop1(0x01, 31, F_ONE)); // depth = 1.0
    w.push(vop1(0x01, 32, F_ZERO)); // mv_x = 0.0
    w.push(vop1(0x01, 33, F_ZERO)); // mv_y = 0.0

    // =========================================================================
    // 2) Floor Color & Depth (blend in if hit_floor == 1)
    // =========================================================================
    // px = cam_x + ray_dx * t_floor -> v40; pz = cam_z + ray_dz * t_floor -> v41
    emit_madd(&mut w, 40, 12, 26, vgpr(46));
    emit_madd(&mut w, 41, 14, 26, vgpr(48));
    // fx = fract(px * 1.25), fz = fract(pz * 1.25)
    emit_mov_f32_lit(&mut w, 42, 1.25);
    w.push(vop2(0x08, 40, 40, vgpr(42)));
    w.push(vop1(0x20, 40, vgpr(40))); // v_fract_f32
    w.push(vop2(0x08, 41, 41, vgpr(42)));
    w.push(vop1(0x20, 41, vgpr(41)));
    // is_line: fx < 0.07 || fz < 0.07
    emit_mov_f32_lit(&mut w, 42, 0.07);
    w.push(vopc(0x04, 40, vgpr(42))); // 0.07 > fx
    w.push(vop1(0x01, 53, inline_u32(0)));
    w.push(vop1(0x01, 54, inline_u32(1)));
    w.push(vop2(0x01, 55, 54, vgpr(53)));
    w.push(vopc(0x04, 41, vgpr(42))); // 0.07 > fz
    w.push(vop2(0x01, 55, 54, vgpr(55)));

    // fog = 1.0 / (1.0 + 0.035 * t_floor * t_floor) -> v40
    w.push(vop2(0x08, 40, 26, vgpr(26)));
    emit_mov_f32_lit(&mut w, 41, 0.035);
    emit_madd(&mut w, 40, 40, 41, F_ONE);
    w.push(vop1(0x2A, 40, vgpr(40)));

    // Floor RGB: tile (14, 24, 34), grid line (28, 185, 130)
    emit_mov_f32_lit(&mut w, 56, 14.0);
    emit_mov_f32_lit(&mut w, 57, 24.0);
    emit_mov_f32_lit(&mut w, 58, 34.0);
    w.push(vopc(0xCA, 55, inline_u32(1))); // is_line == 1
    emit_mov_f32_lit(&mut w, 41, 28.0);
    w.push(vop2(0x01, 56, 41, vgpr(56)));
    emit_mov_f32_lit(&mut w, 41, 185.0);
    w.push(vop2(0x01, 57, 41, vgpr(57)));
    emit_mov_f32_lit(&mut w, 41, 130.0);
    w.push(vop2(0x01, 58, 41, vgpr(58)));

    // Attenuate by fog + ambient (8, 12, 18)
    emit_mov_f32_lit(&mut w, 41, 8.0);
    emit_madd(&mut w, 56, 56, 40, vgpr(41));
    emit_mov_f32_lit(&mut w, 41, 12.0);
    emit_madd(&mut w, 57, 57, 40, vgpr(41));
    emit_mov_f32_lit(&mut w, 41, 18.0);
    emit_madd(&mut w, 58, 58, 40, vgpr(41));

    // Apply floor if hit_floor == 1
    w.push(vopc(0xCA, 27, inline_u32(1)));
    w.push(vop2(0x01, 28, 56, vgpr(28)));
    w.push(vop2(0x01, 29, 57, vgpr(29)));
    w.push(vop2(0x01, 30, 58, vgpr(30)));
    emit_mov_f32_lit(&mut w, 40, 0.05);
    w.push(vop2(0x08, 40, 26, vgpr(40)));
    w.push(vop2(0x0F, 40, 40, F_ONE));
    w.push(vopc(0xCA, 27, inline_u32(1)));
    w.push(vop2(0x01, 31, 40, vgpr(31)));

    // =========================================================================
    // 3) Cube Shading, Depth & Motion Vectors (apply if hit_cube == 1 && hit_floor == 0)
    // =========================================================================
    // use_cube (v34) = hit_cube & (1 - hit_floor)
    w.push(vop2(0x26, 40, 27, inline_u32(1))); // 1 - hit_floor
    w.push(vop2(0x1B, 34, 25, vgpr(40))); // v_and_b32

    // N_obj = (v53, v54, v55)
    w.push(vop1(0x01, 53, F_ZERO));
    w.push(vop1(0x01, 54, F_ZERO));
    w.push(vop1(0x01, 55, F_ZERO));
    w.push(vopc(0xCA, 23, inline_u32(0)));
    w.push(vop2(0x01, 53, 24, vgpr(53)));
    w.push(vopc(0xCA, 23, inline_u32(1)));
    w.push(vop2(0x01, 54, 24, vgpr(54)));
    w.push(vopc(0xCA, 23, inline_u32(2)));
    w.push(vop2(0x01, 55, 24, vgpr(55)));

    // N_world = transpose(inv_rot) * N_obj -> (v56, v57, v58)
    emit_mat3_mul(&mut w, 8, 53, 54, 55, 56, 57, 58, true);

    // ndotl = max(dot(N_world, (0.50, 0.76, 0.42)), 0.0) -> v40
    emit_mov_f32_lit(&mut w, 41, 0.50);
    w.push(vop2(0x08, 40, 56, vgpr(41)));
    emit_mov_f32_lit(&mut w, 41, 0.76);
    emit_madd(&mut w, 40, 57, 41, vgpr(40));
    emit_mov_f32_lit(&mut w, 41, 0.42);
    emit_madd(&mut w, 40, 58, 41, vgpr(40));
    w.push(vop2(0x10, 40, 40, F_ZERO));

    // light = 0.28 + 0.72 * ndotl -> v40
    emit_mov_f32_lit(&mut w, 41, 0.72);
    emit_mov_f32_lit(&mut w, 42, 0.28);
    emit_madd(&mut w, 40, 40, 41, vgpr(42));

    // Face base RGB -> (v56, v57, v58):
    // X axis: (16, 185, 129), Y axis: (24, 216, 192), Z axis: (56, 189, 248)
    emit_mov_f32_lit(&mut w, 56, 16.0);
    emit_mov_f32_lit(&mut w, 57, 185.0);
    emit_mov_f32_lit(&mut w, 58, 129.0);
    w.push(vopc(0xCA, 23, inline_u32(1)));
    emit_mov_f32_lit(&mut w, 41, 24.0);
    w.push(vop2(0x01, 56, 41, vgpr(56)));
    emit_mov_f32_lit(&mut w, 41, 216.0);
    w.push(vop2(0x01, 57, 41, vgpr(57)));
    emit_mov_f32_lit(&mut w, 41, 192.0);
    w.push(vop2(0x01, 58, 41, vgpr(58)));

    w.push(vopc(0xCA, 23, inline_u32(2)));
    emit_mov_f32_lit(&mut w, 41, 56.0);
    w.push(vop2(0x01, 56, 41, vgpr(56)));
    emit_mov_f32_lit(&mut w, 41, 189.0);
    w.push(vop2(0x01, 57, 41, vgpr(57)));
    emit_mov_f32_lit(&mut w, 41, 248.0);
    w.push(vop2(0x01, 58, 41, vgpr(58)));

    // Multiply by light (v40)
    w.push(vop2(0x08, 56, 56, vgpr(40)));
    w.push(vop2(0x08, 57, 57, vgpr(40)));
    w.push(vop2(0x08, 58, 58, vgpr(40)));

    // Apply cube color if use_cube == 1
    w.push(vopc(0xCA, 34, inline_u32(1)));
    w.push(vop2(0x01, 28, 56, vgpr(28)));
    w.push(vop2(0x01, 29, 57, vgpr(29)));
    w.push(vop2(0x01, 30, 58, vgpr(30)));

    // Cube depth = clamp(tmin * 0.05, 0.0, 0.99)
    emit_mov_f32_lit(&mut w, 40, 0.05);
    w.push(vop2(0x08, 40, 21, vgpr(40)));
    w.push(vop2(0x10, 40, 40, F_ZERO));
    w.push(vop2(0x0F, 40, 40, F_ONE));
    w.push(vopc(0xCA, 34, inline_u32(1)));
    w.push(vop2(0x01, 31, 40, vgpr(31)));

    // Cube Motion Vectors:
    // P_obj = O_obj + D_obj * tmin -> (v53, v54, v55)
    emit_madd(&mut w, 53, 18, 21, vgpr(15));
    emit_madd(&mut w, 54, 19, 21, vgpr(16));
    emit_madd(&mut w, 55, 20, 21, vgpr(17));

    // P_prev = prev_rot * P_obj -> (v56, v57, v58)
    emit_mat3_mul(&mut w, 44, 53, 54, 55, 56, 57, 58, false);

    // V = P_prev - cam_O -> (v56, v57, v58)
    w.push(vop2(0x04, 56, 46, vgpr(56))); // P_prev.x - cam_x
    w.push(vop2(0x04, 57, 47, vgpr(57))); // P_prev.y - cam_y
    w.push(vop2(0x04, 58, 48, vgpr(58))); // P_prev.z - cam_z

    // inv_vz = 1.0 / (-V.z) -> v40
    w.push(vop2(0x08, 40, 58, F_NEG_ONE));
    w.push(vop1(0x2A, 40, vgpr(40)));

    // prev_ndc_x = (V.x * inv_vz) / (tan_half_fov * aspect) -> v41
    w.push(vop2(0x08, 41, 56, vgpr(40)));
    w.push(vop2(0x08, 42, 43, vgpr(45)));
    w.push(vop1(0x2A, 42, vgpr(42)));
    w.push(vop2(0x08, 41, 41, vgpr(42)));

    // prev_ndc_y = -((V.y * inv_vz) - cam_pitch_tan) / tan_half_fov -> v42
    w.push(vop2(0x08, 42, 57, vgpr(40)));
    w.push(vop2(0x04, 42, 44, vgpr(42))); // (V.y * inv_vz) - cam_pitch_tan
    w.push(vop1(0x2A, 59, vgpr(43))); // 1.0 / tan_half_fov
    w.push(vop2(0x08, 42, 42, vgpr(59)));
    w.push(vop2(0x08, 42, 42, F_NEG_ONE));

    // prev_px_x = (prev_ndc_x * 0.5 + 0.5) * render_w; mv_x = curr_px_x - prev_px_x
    w.push(vop1(0x06, 59, 0)); // f32(render_w)
    w.push(vop2(0x08, 41, 41, F_HALF));
    w.push(vop2(0x03, 41, 41, F_HALF));
    w.push(vop2(0x08, 41, 41, vgpr(59)));
    w.push(vop2(0x04, 41, 41, vgpr(8))); // curr_px_x - prev_px_x

    // prev_px_y = (prev_ndc_y * 0.5 + 0.5) * render_h; mv_y = curr_px_y - prev_px_y
    w.push(vop1(0x06, 59, 1)); // f32(render_h)
    w.push(vop2(0x08, 42, 42, F_HALF));
    w.push(vop2(0x03, 42, 42, F_HALF));
    w.push(vop2(0x08, 42, 42, vgpr(59)));
    w.push(vop2(0x04, 42, 42, vgpr(9))); // curr_px_y - prev_px_y

    w.push(vopc(0xCA, 34, inline_u32(1)));
    w.push(vop2(0x01, 32, 41, vgpr(32)));
    w.push(vop2(0x01, 33, 42, vgpr(33)));

    // =========================================================================
    // 4) Pack RGBA8 & Store Color (u0), Depth (u1), Motion Vectors (u2)
    // =========================================================================
    emit_mov_f32_lit(&mut w, 40, 255.0);
    for ch_reg in [28u32, 29, 30] {
        w.push(vop2(0x10, ch_reg, ch_reg, F_ZERO));
        w.push(vop2(0x0F, ch_reg, ch_reg, vgpr(40)));
        w.push(vop1(0x07, ch_reg, vgpr(ch_reg))); // v_cvt_u32_f32
    }

    w.push(vop1(0x01, 35, LITERAL));
    w.push(0xFF00_0000);
    w.push(vop2(0x1A, 30, 30, inline_u32(16)));
    w.push(vop2(0x1A, 29, 29, inline_u32(8)));
    w.push(vop2(0x1C, 35, 35, vgpr(30)));
    w.push(vop2(0x1C, 35, 35, vgpr(29)));
    w.push(vop2(0x1C, 35, 35, vgpr(28)));

    w.extend(mubuf(0x1C, 35, 4, 4, true)); // UAV0: Color RGBA8
    w.extend(mubuf(0x1C, 31, 4, 8, true)); // UAV1: Depth R32F
    w.extend(mubuf(0x1D, 32, 5, 12, true)); // UAV2: Motion Vectors RG32F (v32, v33)
    w.push(0xBF81_0000); // s_endpgm

    let code: Vec<u8> = w.into_iter().flat_map(u32::to_le_bytes).collect();
    NyxsShaderPackage {
        stage: ShaderStage::Compute,
        workgroup: [8, 8, 1],
        code,
        inputs: vec![
            NyxsInput {
                is_sgpr: false,
                reg: 0,
                kind: NyxsInputKind::ThreadIdInGroup(0),
            },
            NyxsInput {
                is_sgpr: false,
                reg: 1,
                kind: NyxsInputKind::ThreadIdInGroup(1),
            },
            NyxsInput {
                is_sgpr: true,
                reg: 2,
                kind: NyxsInputKind::GroupId(0),
            },
            NyxsInput {
                is_sgpr: true,
                reg: 3,
                kind: NyxsInputKind::GroupId(1),
            },
        ],
        exports: Vec::new(),
        root_shapes: vec![
            NyxsRootShape::Constants(2),
            NyxsRootShape::Descriptor,
            NyxsRootShape::Descriptor,
            NyxsRootShape::Descriptor,
            NyxsRootShape::Descriptor,
        ],
        sgpr_bindings: vec![
            (0, NyxsSgprBinding::Constant { field: 0, dword: 0 }),
            (1, NyxsSgprBinding::Constant { field: 0, dword: 1 }),
            (4, NyxsSgprBinding::Descriptor { field: 1, dword: 0 }),
            (5, NyxsSgprBinding::Descriptor { field: 1, dword: 1 }),
            (6, NyxsSgprBinding::Descriptor { field: 1, dword: 2 }),
            (7, NyxsSgprBinding::Descriptor { field: 1, dword: 3 }),
            (8, NyxsSgprBinding::Descriptor { field: 2, dword: 0 }),
            (9, NyxsSgprBinding::Descriptor { field: 2, dword: 1 }),
            (10, NyxsSgprBinding::Descriptor { field: 2, dword: 2 }),
            (11, NyxsSgprBinding::Descriptor { field: 2, dword: 3 }),
            (12, NyxsSgprBinding::Descriptor { field: 3, dword: 0 }),
            (13, NyxsSgprBinding::Descriptor { field: 3, dword: 1 }),
            (14, NyxsSgprBinding::Descriptor { field: 3, dword: 2 }),
            (15, NyxsSgprBinding::Descriptor { field: 3, dword: 3 }),
            (16, NyxsSgprBinding::Descriptor { field: 4, dword: 0 }),
            (17, NyxsSgprBinding::Descriptor { field: 4, dword: 1 }),
            (18, NyxsSgprBinding::Descriptor { field: 4, dword: 2 }),
            (19, NyxsSgprBinding::Descriptor { field: 4, dword: 3 }),
        ],
        initialized_sgprs: None,
        lds_dwords: 0,
        wave64: false,
        has_static_samplers: false,
    }
    .encode()
}

/// Build the clean-room 3D Temporal Geometry `.szvd` archive at `dest_szvd`.
pub fn build_homebrew_3d_szvd(dest_szvd: &Path) -> Result<()> {
    let stage = std::env::temp_dir().join(format!(
        "nyxia-hb3d-stage-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    let _ = fs::remove_dir_all(&stage);
    fs::create_dir_all(&stage)?;
    let config_xml = concat!(
        "<?xml version=\"1.0\" encoding=\"utf-8\"?>\n",
        "<Game configVersion=\"1\">\n",
        "  <Identity Name=\"Nyxia.Homebrew3dTemporal\" Publisher=\"CN=Nyxia\" Version=\"0.1.0.0\"/>\n",
        "  <ExecutableList>\n",
        "    <Executable Name=\"nyxia_3d_demo.exe\" TargetDeviceFamily=\"XboxScarlett\"/>\n",
        "  </ExecutableList>\n",
        "  <ShellVisuals DefaultDisplayName=\"Nyxia 3D Temporal Demo\"/>\n",
        "</Game>\n",
    );
    fs::write(stage.join("MicrosoftGame.config"), config_xml)?;
    // Store the compiled GFX10.3 NYXS shader payload inside the .szvd archive.
    fs::write(stage.join("scene3d.nyxs"), build_homebrew_3d_compute_nyxs())?;
    let res = SzvdWriter::pack_dir(&stage, dest_szvd, SzvdOptions::default());
    let _ = fs::remove_dir_all(&stage);
    res?;
    Ok(())
}

/// Shared live configuration for interactive 3D Temporal Demo sessions.
#[derive(Debug, Clone)]
pub struct Demo3dSettings {
    pub backend: UpscalerBackend,
    pub quality: UpscalerQuality,
    pub sharpness: f32,
    pub frame_cap: FrameCapMode,
}

impl Default for Demo3dSettings {
    fn default() -> Self {
        Self {
            backend: UpscalerBackend::BuiltInTemporal,
            quality: UpscalerQuality::Quality,
            sharpness: 0.35,
            frame_cap: FrameCapMode::Fps60,
        }
    }
}

/// Run the 3D Temporal Geometry GFX10.3 homebrew demo headlessly for CLI / CI.
pub fn run_homebrew_3d_demo_cli(
    device: Option<usize>,
    validation: bool,
    dump_png: Option<&Path>,
) -> Result<()> {
    let started = Instant::now();
    let baseline = validation_errors();
    let frame_sink = Arc::new(FrameSink::new());
    let _readback_guard = frame_sink.acquire_continuous_readback();
    let input_target = Arc::new(Mutex::new(None));
    let logs = Arc::new(Mutex::new(Vec::new()));
    let state = Arc::new(Mutex::new(RuntimeState::Starting));
    let val_errs = Arc::new(AtomicUsize::new(0));
    let settings = Arc::new(Mutex::new(Demo3dSettings::default()));

    let sink_bg = Arc::clone(&frame_sink);
    let input_bg = Arc::clone(&input_target);
    let logs_bg = Arc::clone(&logs);
    let state_bg = Arc::clone(&state);
    let val_bg = Arc::clone(&val_errs);
    let settings_bg = Arc::clone(&settings);

    let handle = std::thread::Builder::new()
        .name("nyxia-homebrew-3d-cli".to_string())
        .spawn(move || {
            run_3d_session_thread(
                device,
                validation,
                Some(5), // frames 0..4 so temporal accumulation + motion reprojection run
                sink_bg,
                input_bg,
                logs_bg,
                state_bg,
                val_bg,
                settings_bg,
            );
        })
        .context("spawn headless 3d homebrew thread")?;

    let frame = frame_sink.wait_for_frame(5, Duration::from_secs(15));
    let st = state.lock().unwrap_or_else(|p| p.into_inner()).clone();
    frame_sink.request_stop();
    let _ = handle.join();
    let adapter = match st {
        RuntimeState::Running { adapter_name } => adapter_name,
        RuntimeState::Stopped => "Vulkan".to_string(),
        RuntimeState::Failed(err) => {
            let log_dump = logs.lock().unwrap_or_else(|p| p.into_inner()).join("\n");
            return Err(anyhow!("homebrew-3d demo failed: {err}\n{log_dump}"));
        }
        _ => "Vulkan".to_string(),
    };

    let frame = frame.ok_or_else(|| {
        let log_dump = logs.lock().unwrap_or_else(|p| p.into_inner()).join("\n");
        anyhow!("homebrew-3d demo timed out waiting for 5 frames\n{log_dump}")
    })?;

    let total_val_errs = val_errs
        .load(Ordering::Acquire)
        .max(validation_errors().saturating_sub(baseline));
    ensure!(
        total_val_errs == 0,
        "Vulkan validation reported {total_val_errs} error(s)"
    );

    if let Some(out_path) = dump_png {
        if let Some(parent) = out_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let img = image::RgbaImage::from_raw(frame.width, frame.height, frame.rgba8.clone())
            .ok_or_else(|| anyhow!("invalid RGBA8 frame buffer dimensions"))?;
        img.save(out_path)
            .with_context(|| format!("save PNG {}", out_path.display()))?;
    }

    let cfg = settings.lock().unwrap_or_else(|p| p.into_inner()).clone();
    let [rw, rh] = cfg.quality.render_size([DEMO_WIDTH, DEMO_HEIGHT]);
    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
    println!(
        "nyxia homebrew-3d PASS: device={adapter} | render={rw}x{rh} | display={}x{} | backend={} | frames={} | validation_errors={total_val_errs} | elapsed_ms={elapsed_ms:.2}",
        frame.width,
        frame.height,
        cfg.backend.short_id(),
        frame_sink.frame_count(),
    );
    Ok(())
}

/// Run the 3D Temporal Geometry demo session (headless or interactive GUI).
#[allow(clippy::too_many_arguments)]
pub fn run_3d_session_thread(
    device: Option<usize>,
    validation: bool,
    max_frames: Option<u64>,
    frame_sink: Arc<FrameSink>,
    input_target: Arc<Mutex<Option<Arc<VirtualInput>>>>,
    logs: Arc<Mutex<Vec<String>>>,
    state: Arc<Mutex<RuntimeState>>,
    val_errs: Arc<AtomicUsize>,
    settings: Arc<Mutex<Demo3dSettings>>,
) {
    let baseline = validation_errors();
    let res = run_3d_session_inner(
        device,
        validation,
        max_frames,
        &frame_sink,
        &input_target,
        &logs,
        &state,
        &settings,
    );
    let errs = validation_errors().saturating_sub(baseline);
    val_errs.store(errs, Ordering::Release);

    if let Err(err) = res {
        logs.lock()
            .unwrap_or_else(|p| p.into_inner())
            .push(format!("3D session error: {err:#}"));
        *state.lock().unwrap_or_else(|p| p.into_inner()) = RuntimeState::Failed(format!("{err:#}"));
    } else {
        *state.lock().unwrap_or_else(|p| p.into_inner()) = RuntimeState::Stopped;
    }
}

#[allow(clippy::too_many_arguments)]
fn run_3d_session_inner(
    device: Option<usize>,
    validation: bool,
    max_frames: Option<u64>,
    frame_sink: &Arc<FrameSink>,
    input_target: &Arc<Mutex<Option<Arc<VirtualInput>>>>,
    logs: &Arc<Mutex<Vec<String>>>,
    state: &Arc<Mutex<RuntimeState>>,
    settings: &Arc<Mutex<Demo3dSettings>>,
) -> Result<()> {
    let push_log = |msg: String| {
        let mut g = logs.lock().unwrap_or_else(|p| p.into_inner());
        if g.len() > 200 {
            g.remove(0);
        }
        g.push(msg);
    };

    let szvd_path = std::env::temp_dir().join(format!(
        "nyxia-hb3d-{}-{:?}.szvd",
        std::process::id(),
        std::thread::current().id()
    ));
    build_homebrew_3d_szvd(&szvd_path)?;
    let reader: Arc<dyn TitleVfs> = Arc::new(SzvdReader::open(&szvd_path)?);
    let vfs = Arc::new(LayeredVfs::new(vec![reader])?);
    let _ = fs::remove_file(&szvd_path);

    let nyxs_handle = vfs.open("scene3d.nyxs")?;
    let nyxs_stat = vfs.stat("scene3d.nyxs")?;
    let mut nyxs_bytes = vec![0u8; nyxs_stat.size as usize];
    let n = vfs.read_at(&nyxs_handle, 0, &mut nyxs_bytes)?;
    nyxs_bytes.truncate(n);

    push_log("Initializing Gantry VkHost (Vulkan 1.3) for 3D Temporal Demo...".to_string());
    let vk_ctx = GantryContext::new(validation, device, None)
        .map_err(|e| anyhow!("Vulkan 1.3 initialization failed: {e}"))?;
    let host: Arc<dyn HostGpu> =
        Arc::new(VkHost::new(vk_ctx).map_err(|e| anyhow!("Gantry VkHost creation failed: {e}"))?);
    let adapter_name = host.adapter_info().name.clone();
    push_log(format!("GPU adapter ready: {adapter_name}"));
    *state.lock().unwrap_or_else(|p| p.into_inner()) = RuntimeState::Running { adapter_name };

    let vinput = Arc::new(VirtualInput::new());
    *input_target.lock().unwrap_or_else(|p| p.into_inner()) = Some(Arc::clone(&vinput));

    let cache = ShaderCache::new();
    let spirv_words = cache.get_or_compile(&nyxs_bytes, ShaderStage::Compute)?;

    let root_params = [
        RootParameter::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 2,
        },
        RootParameter::Uav {
            shader_register: 0,
            register_space: 0,
        },
        RootParameter::Uav {
            shader_register: 1,
            register_space: 0,
        },
        RootParameter::Uav {
            shader_register: 2,
            register_space: 0,
        },
        RootParameter::Srv {
            shader_register: 0,
            register_space: 0,
        },
    ];
    let root_sig = host.create_root_signature(&RootSignatureDesc::new(&root_params))?;

    let pso = host.create_compute_pipeline(&ComputePipelineDesc::new(
        root_sig,
        ShaderDesc::new(
            ShaderStage::Compute,
            ShaderCode::Spirv(&spirv_words),
            "main",
        ),
    ))?;

    let max_pixels = (DEMO_WIDTH as u64) * (DEMO_HEIGHT as u64);
    let uav_usage = BufferUsage {
        copy_source: true,
        unordered_access: true,
        ..BufferUsage::NONE
    };
    let color_uav = host.create_buffer(
        &BufferDesc::new(max_pixels * 4, uav_usage).in_memory(MemoryClass::Device),
    )?;
    let depth_uav = host.create_buffer(
        &BufferDesc::new(max_pixels * 4, uav_usage).in_memory(MemoryClass::Device),
    )?;
    let mv_uav = host.create_buffer(
        &BufferDesc::new(max_pixels * 8, uav_usage).in_memory(MemoryClass::Device),
    )?;
    let uniform_size = size_of::<Uniforms3d>() as u64;
    let uniform_upload = host.create_buffer(
        &BufferDesc::new(
            uniform_size,
            BufferUsage {
                copy_source: true,
                ..BufferUsage::NONE
            },
        )
        .in_memory(MemoryClass::Upload),
    )?;
    let uniform_srv = host.create_buffer(
        &BufferDesc::new(
            uniform_size,
            BufferUsage {
                copy_dest: true,
                shader_read: true,
                ..BufferUsage::NONE
            },
        )
        .in_memory(MemoryClass::Device),
    )?;
    let color_rb = host.create_buffer(
        &BufferDesc::new(max_pixels * 4, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
    )?;
    let depth_rb = host.create_buffer(
        &BufferDesc::new(max_pixels * 4, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
    )?;
    let mv_rb = host.create_buffer(
        &BufferDesc::new(max_pixels * 8, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
    )?;
    let cmd = host.create_command_list(CommandListKind::Compute)?;
    let fence = host.create_fence(0)?;

    let clock = default_clock();
    let started = Instant::now();
    let mut active_backend = settings.lock().unwrap_or_else(|p| p.into_inner()).backend;
    let mut upscaler = create_upscaler(active_backend);
    let mut out_rgba8 = Vec::new();
    let mut depth_f32 = Vec::new();
    let mut mv_f32 = Vec::new();

    let mut yaw = 0.55f32;
    let mut pitch = 0.38f32;
    let mut prev_yaw = yaw;
    let mut prev_pitch = pitch;
    let mut cam_x = 0.0f32;
    let mut cam_y = 0.85f32;
    let mut cam_z = 3.1f32;

    let mut frame_idx = 0u64;
    let mut fence_val = 0u64;
    let mut next_deadline_ns = clock.now_nanos();

    while !frame_sink.is_stop_requested() {
        if let Some(limit) = max_frames
            && frame_idx >= limit
        {
            break;
        }

        let cfg = settings.lock().unwrap_or_else(|p| p.into_inner()).clone();
        if cfg.backend != active_backend {
            active_backend = cfg.backend;
            upscaler = create_upscaler(active_backend);
        }

        let [rw, rh] = if cfg.backend == UpscalerBackend::Off {
            [DEMO_WIDTH, DEMO_HEIGHT]
        } else {
            cfg.quality.render_size([DEMO_WIDTH, DEMO_HEIGHT])
        };
        let jitter = if cfg.backend == UpscalerBackend::Off {
            [0.0, 0.0]
        } else {
            Halton23::jitter_for_frame(frame_idx)
        };

        // Read WASD / Arrow keys from VirtualInput when interactive.
        if max_frames.is_none() {
            let gp: GamepadState = vinput.gamepad_state(0).unwrap_or_default();
            if gp.buttons & 0x0001 != 0 {
                pitch += 0.03;
                cam_y = (cam_y + 0.02).min(2.2);
            }
            if gp.buttons & 0x0002 != 0 {
                pitch -= 0.03;
                cam_y = (cam_y - 0.02).max(0.2);
            }
            if gp.buttons & 0x0004 != 0 {
                yaw -= 0.04;
                cam_x = (cam_x - 0.02).max(-1.4);
            }
            if gp.buttons & 0x0008 != 0 {
                yaw += 0.04;
                cam_x = (cam_x + 0.02).min(1.4);
            }
            if gp.buttons & 0x1000 != 0 {
                cam_z = (cam_z - 0.03).max(2.0);
            }
            if gp.buttons & 0x0010 != 0 {
                yaw = 0.55;
                pitch = 0.38;
                cam_x = 0.0;
                cam_y = 0.85;
                cam_z = 3.1;
            }
        }

        let curr_rot = mat3_rot_yx(yaw, pitch);
        let prev_rot = mat3_rot_yx(prev_yaw, prev_pitch);
        let uniforms = Uniforms3d {
            jitter_x: jitter[0],
            jitter_y: jitter[1],
            inv_rot: mat3_transpose(curr_rot),
            prev_rot,
            cam_x,
            cam_y,
            cam_z,
            tan_half_fov: 0.52,
            floor_y: -1.15,
            cube_half: 0.72,
            cam_pitch_tan: -0.22,
        };
        {
            let mut mapped = host.map_buffer(uniform_upload, 0, uniform_size)?;
            mapped.write(0, pod_slice(&uniforms))?;
            host.unmap_buffer(mapped);
        }

        let r_pixels = (rw as u64) * (rh as u64);
        host.begin_command_list(cmd)?;
        let srv_init_state = if frame_idx == 0 {
            ResourceState::Common
        } else {
            ResourceState::ShaderResource
        };
        let uav_init_state = if frame_idx == 0 {
            ResourceState::Common
        } else {
            ResourceState::CopySource
        };
        let rb_init_state = if frame_idx == 0 {
            [
                Barrier::buffer(color_rb, ResourceState::Common, ResourceState::CopyDest),
                Barrier::buffer(depth_rb, ResourceState::Common, ResourceState::CopyDest),
                Barrier::buffer(mv_rb, ResourceState::Common, ResourceState::CopyDest),
            ]
            .to_vec()
        } else {
            Vec::new()
        };
        let mut pre_barriers = vec![
            Barrier::buffer(uniform_srv, srv_init_state, ResourceState::CopyDest),
            Barrier::buffer(color_uav, uav_init_state, ResourceState::UnorderedAccess),
            Barrier::buffer(depth_uav, uav_init_state, ResourceState::UnorderedAccess),
            Barrier::buffer(mv_uav, uav_init_state, ResourceState::UnorderedAccess),
        ];
        pre_barriers.extend(rb_init_state);
        host.barriers(cmd, &pre_barriers)?;
        host.copy_buffer(
            cmd,
            &BufferCopy::new(
                BufferRange::new(uniform_upload, 0, uniform_size),
                uniform_srv,
                0,
            ),
        )?;
        host.barriers(
            cmd,
            &[Barrier::buffer(
                uniform_srv,
                ResourceState::CopyDest,
                ResourceState::ShaderResource,
            )],
        )?;
        host.bind_compute_pipeline(cmd, pso)?;
        host.set_root_constants(cmd, RootConstants::new(0, &[rw, rh]))?;
        host.set_root_descriptor(
            cmd,
            RootDescriptor {
                parameter: 1,
                address: host.buffer_address(color_uav)?,
                size: max_pixels * 4,
            },
        )?;
        host.set_root_descriptor(
            cmd,
            RootDescriptor {
                parameter: 2,
                address: host.buffer_address(depth_uav)?,
                size: max_pixels * 4,
            },
        )?;
        host.set_root_descriptor(
            cmd,
            RootDescriptor {
                parameter: 3,
                address: host.buffer_address(mv_uav)?,
                size: max_pixels * 8,
            },
        )?;
        host.set_root_descriptor(
            cmd,
            RootDescriptor {
                parameter: 4,
                address: host.buffer_address(uniform_srv)?,
                size: uniform_size,
            },
        )?;
        host.dispatch(cmd, DispatchArgs::new(rw.div_ceil(8), rh.div_ceil(8), 1))?;
        host.barriers(
            cmd,
            &[
                Barrier::buffer(
                    color_uav,
                    ResourceState::UnorderedAccess,
                    ResourceState::CopySource,
                ),
                Barrier::buffer(
                    depth_uav,
                    ResourceState::UnorderedAccess,
                    ResourceState::CopySource,
                ),
                Barrier::buffer(
                    mv_uav,
                    ResourceState::UnorderedAccess,
                    ResourceState::CopySource,
                ),
            ],
        )?;
        host.copy_buffer(
            cmd,
            &BufferCopy::new(BufferRange::new(color_uav, 0, r_pixels * 4), color_rb, 0),
        )?;
        host.copy_buffer(
            cmd,
            &BufferCopy::new(BufferRange::new(depth_uav, 0, r_pixels * 4), depth_rb, 0),
        )?;
        host.copy_buffer(
            cmd,
            &BufferCopy::new(BufferRange::new(mv_uav, 0, r_pixels * 8), mv_rb, 0),
        )?;
        host.end_command_list(cmd)?;

        fence_val += 1;
        host.submit(&SubmitDesc::new(&[cmd]).signalling(fence, fence_val))?;
        host.wait_fence(fence, fence_val, Some(5_000_000_000))?;

        let mut color_bytes = vec![0u8; (r_pixels * 4) as usize];
        let mut depth_bytes = vec![0u8; (r_pixels * 4) as usize];
        let mut mv_bytes = vec![0u8; (r_pixels * 8) as usize];
        {
            let mut mapped = host.map_buffer(color_rb, 0, r_pixels * 4)?;
            mapped.read(0, &mut color_bytes)?;
            host.unmap_buffer(mapped);
        }
        {
            let mut mapped = host.map_buffer(depth_rb, 0, r_pixels * 4)?;
            mapped.read(0, &mut depth_bytes)?;
            host.unmap_buffer(mapped);
        }
        {
            let mut mapped = host.map_buffer(mv_rb, 0, r_pixels * 8)?;
            mapped.read(0, &mut mv_bytes)?;
            host.unmap_buffer(mapped);
        }

        depth_f32.resize(r_pixels as usize, 1.0);
        for (i, ch) in depth_bytes.chunks_exact(4).enumerate() {
            depth_f32[i] = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
        }
        mv_f32.resize(r_pixels as usize, [0.0; 2]);
        for (i, ch) in mv_bytes.chunks_exact(8).enumerate() {
            mv_f32[i] = [
                f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]),
                f32::from_le_bytes([ch[4], ch[5], ch[6], ch[7]]),
            ];
        }

        if cfg.backend == UpscalerBackend::Off {
            out_rgba8 = color_bytes;
        } else {
            let inputs = TemporalInputs {
                color_rgba8: &color_bytes,
                depth_r32f: &depth_f32,
                motion_vectors_rg32f: &mv_f32,
                jitter_px: jitter,
                render_size: [rw, rh],
                display_size: [DEMO_WIDTH, DEMO_HEIGHT],
                delta_time_ms: 16.67,
                reset: frame_idx == 0,
                sharpness: cfg.sharpness,
            };
            upscaler.upscale(&inputs, &mut out_rgba8)?;
        }

        frame_sink.publish(PresentedFrame {
            width: DEMO_WIDTH,
            height: DEMO_HEIGHT,
            rgba8: out_rgba8.clone(),
            frame_index: frame_idx,
            elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
        });

        prev_yaw = yaw;
        prev_pitch = pitch;
        yaw += 0.055;
        pitch += 0.018;
        frame_idx += 1;

        if max_frames.is_none() {
            let interval_ns = cfg.frame_cap.target_interval_ns();
            if interval_ns > 0 {
                next_deadline_ns += interval_ns;
                let now = clock.now_nanos();
                if now < next_deadline_ns {
                    let rem = next_deadline_ns - now;
                    if rem > 2_000_000 {
                        std::thread::sleep(Duration::from_nanos(rem - 2_000_000));
                    }
                    while clock.now_nanos() < next_deadline_ns {
                        std::hint::spin_loop();
                    }
                } else {
                    next_deadline_ns = now;
                }
            }
        }
    }

    host.destroy_fence(fence);
    host.destroy_command_list(cmd);
    host.destroy_compute_pipeline(pso);
    host.destroy_root_signature(root_sig);
    for b in [
        color_uav,
        depth_uav,
        mv_uav,
        uniform_upload,
        uniform_srv,
        color_rb,
        depth_rb,
        mv_rb,
    ] {
        host.destroy_buffer(b);
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn homebrew_3d_nyxs_compiles_to_spirv_cleanly() {
        let nyxs = build_homebrew_3d_compute_nyxs();
        let cache = ShaderCache::new();
        let compiled = cache
            .get_or_compile(&nyxs, ShaderStage::Compute)
            .expect("homebrew 3D NYXS must compile via gfx10-spv");
        assert!(!compiled.is_empty());
    }

    #[test]
    fn homebrew_3d_szvd_packs_and_reads_manifest() {
        let szvd_path =
            std::env::temp_dir().join(format!("nyxia-hb3d-test-{}.szvd", std::process::id()));
        let _ = fs::remove_file(&szvd_path);
        build_homebrew_3d_szvd(&szvd_path).unwrap();
        let reader = SzvdReader::open(&szvd_path).unwrap();
        assert!(reader.stat("MicrosoftGame.config").is_ok());
        assert!(reader.stat("scene3d.nyxs").is_ok());
        let _ = fs::remove_file(&szvd_path);
    }
}
