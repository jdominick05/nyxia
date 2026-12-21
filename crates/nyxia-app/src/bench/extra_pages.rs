use crate::headless_png::encode_rgba_png;

use super::gfx10::{
    F_HALF, F_NEG_ONE, F_ONE, F_TWO, F_ZERO, LITERAL, S_WAITCNT_ZERO, emit_compute_coords,
    emit_pack_and_store_rgba8, inline_u32, mubuf, mubuf_off, standard_bench_nyxs, vgpr, vop1, vop2,
    vopc,
};

/// Page 8 (`fsr4-fg`): High-contrast moving geometric bands, foreground diamond,
/// depth, and 2D motion vectors for `Fsr4TemporalUpscaler` + `FrameGenSynthesizer`.
#[must_use]
pub fn build_bench_fsr4_fg_nyxs() -> Vec<u8> {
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

    // Smooth high-contrast diagonal sine wave (avoids v_fract_f32 1-ULP step flips)
    w.push(vop1(0x01, 40, LITERAL));
    w.push(4.0f32.to_bits());
    w.push(vop2(0x08, 12, 10, vgpr(40)));
    w.push(vop2(0x08, 13, 11, vgpr(40)));
    w.push(vop2(0x03, 12, 12, vgpr(13)));
    w.push(vop2(0x03, 12, 12, vgpr(8)));
    w.push(vop1(0x35, 12, vgpr(12))); // sin in [-1, 1]
    w.push(vop2(0x08, 12, 12, F_HALF));
    w.push(vop2(0x03, 12, 12, F_HALF)); // wave in [0, 1]

    // Emerald/cyan diagonal bands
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
    w.push(0.48f32.to_bits());
    w.push(vop2(0x08, 22, 12, vgpr(40)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.18f32.to_bits());
    w.push(vop2(0x03, 22, 22, vgpr(40)));

    // Depth = 0.85 for background, 0.25 for foreground diamond
    w.push(vop1(0x01, 30, LITERAL));
    w.push(0.85f32.to_bits());
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.25f32.to_bits());
    w.push(vop2(0x08, 14, 8, vgpr(40))); // cx = phase * 0.25
    w.push(vop2(0x04, 15, 14, vgpr(10))); // ndc_x - cx
    w.push(vop2(0x08, 15, 15, vgpr(15)));
    w.push(vop1(0x33, 15, vgpr(15))); // |dx|
    w.push(vop2(0x08, 16, 11, vgpr(11)));
    w.push(vop1(0x33, 16, vgpr(16))); // |dy|
    w.push(vop2(0x03, 15, 15, vgpr(16)));
    w.push(vop1(0x01, 42, F_HALF)); // 0.5 exact threshold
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
    w.extend(mubuf(0x1D, 32, 5, 16, true));

    emit_pack_and_store_rgba8(&mut w);
    standard_bench_nyxs(&w, 0, 2, true)
}

/// Deterministic 64 KiB payload embedded as `assets/gdk_stream.bin` in `nyxia-bench.szvd`.
#[must_use]
pub fn build_gdk_stream_payload() -> Vec<u8> {
    let mut out = vec![0u8; 64 * 1024];
    for (i, b) in out.iter_mut().enumerate() {
        *b = ((i.wrapping_mul(131) ^ (i >> 8).wrapping_mul(17)) & 0xFF) as u8;
    }
    out
}

/// Page 9 (`xbox-gdk`): Visualizes live Milestone 5C Xbox GDK, `DirectStorage`,
/// and `XAudio2` subsystem pass bars + harmonic stereo waveform.
#[must_use]
pub fn build_bench_xbox_gdk_nyxs() -> Vec<u8> {
    let mut w: Vec<u32> = Vec::new();
    emit_compute_coords(&mut w);

    // SRV0 (s[16:19]): [user_ok, task_ok, dstorage_ok, xaudio_ok, audio_peak, phase]
    w.extend(mubuf_off(0x0C, 6, 0, 12, 0)); // user_ok
    w.extend(mubuf_off(0x0C, 7, 0, 12, 4)); // task_ok
    w.extend(mubuf_off(0x0C, 8, 0, 12, 8)); // dstorage_ok
    w.extend(mubuf_off(0x0C, 9, 0, 12, 12)); // xaudio_ok
    w.extend(mubuf_off(0x0C, 10, 0, 12, 16)); // audio_peak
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

    // Dark obsidian background (0.04, 0.06, 0.08)
    w.push(vop1(0x01, 20, LITERAL));
    w.push(0.04f32.to_bits());
    w.push(vop1(0x01, 21, LITERAL));
    w.push(0.06f32.to_bits());
    w.push(vop1(0x01, 22, LITERAL));
    w.push(0.08f32.to_bits());

    // 4 horizontal subsystem health bars in upper half:
    // y bands: [0.10..0.18], [0.22..0.30], [0.34..0.42], [0.46..0.54], x in [0.12..0.88]
    let bands: [(f32, f32, u32); 4] = [
        (0.10, 0.18, 6), // XUser / XSystem
        (0.22, 0.30, 7), // XTaskQueue / XAsync
        (0.34, 0.42, 8), // DirectStorage .szvd
        (0.46, 0.54, 9), // XAudio2 Stereo
    ];
    for (y0, y1, ok_vgpr) in bands {
        w.push(vop1(0x01, 43, F_ONE));
        w.push(vop1(0x01, 44, LITERAL));
        w.push(y0.to_bits());
        w.push(vopc(0x03, 13, vgpr(44)));
        w.push(vop2(0x01, 43, 43, F_ZERO));
        w.push(vop1(0x01, 44, LITERAL));
        w.push(y1.to_bits());
        w.push(vopc(0x01, 44, vgpr(13)));
        w.push(vop2(0x01, 43, 43, F_ZERO));
        w.push(vop1(0x01, 44, LITERAL));
        w.push(0.12f32.to_bits());
        w.push(vopc(0x03, 12, vgpr(44)));
        w.push(vop2(0x01, 43, 43, F_ZERO));
        w.push(vop1(0x01, 44, LITERAL));
        w.push(0.88f32.to_bits());
        w.push(vopc(0x01, 44, vgpr(12)));
        w.push(vop2(0x01, 43, 43, F_ZERO));
        w.push(vopc(0x01, 43, F_HALF)); // bar_mask in vcc

        // Pass color: (0.10, 0.85 * ok + 0.15, 0.35 * ok + 0.12)
        w.push(vop1(0x01, 40, LITERAL));
        w.push(0.12f32.to_bits());
        w.push(vop2(0x01, 20, 40, vgpr(20)));
        w.push(vop1(0x01, 41, LITERAL));
        w.push(0.76f32.to_bits());
        w.push(vop2(0x08, 40, ok_vgpr, vgpr(41)));
        w.push(vop1(0x01, 41, LITERAL));
        w.push(0.12f32.to_bits());
        w.push(vop2(0x03, 40, 40, vgpr(41)));
        w.push(vop2(0x01, 21, 40, vgpr(21)));
        w.push(vop1(0x01, 41, LITERAL));
        w.push(0.32f32.to_bits());
        w.push(vop2(0x08, 40, ok_vgpr, vgpr(41)));
        w.push(vop1(0x01, 41, LITERAL));
        w.push(0.10f32.to_bits());
        w.push(vop2(0x03, 40, 40, vgpr(41)));
        w.push(vop2(0x01, 22, 40, vgpr(22)));
    }

    // Harmonic waveform in lower half: y_wave = 0.76 + 0.14 * audio_peak * sin(u * 4.0 + phase)
    w.push(vop1(0x01, 40, LITERAL));
    w.push(4.0f32.to_bits());
    w.push(vop2(0x08, 41, 12, vgpr(40)));
    w.push(vop2(0x03, 41, 41, vgpr(11)));
    w.push(vop1(0x35, 41, vgpr(41))); // sin
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.14f32.to_bits());
    w.push(vop2(0x08, 41, 41, vgpr(40)));
    w.push(vop2(0x08, 41, 41, vgpr(10))); // * audio_peak
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.76f32.to_bits());
    w.push(vop2(0x03, 41, 41, vgpr(40)));
    w.push(vop2(0x04, 41, 41, vgpr(13))); // v - y_wave
    w.push(vop2(0x08, 41, 41, vgpr(41)));
    w.push(vop1(0x33, 41, vgpr(41))); // |v - y_wave|
    w.push(vop1(0x01, 42, LITERAL));
    w.push(0.025f32.to_bits());
    w.push(vopc(0x01, 42, vgpr(41)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.25f32.to_bits());
    w.push(vop2(0x01, 20, 40, vgpr(20)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.95f32.to_bits());
    w.push(vop2(0x01, 21, 40, vgpr(21)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.60f32.to_bits());
    w.push(vop2(0x01, 22, 40, vgpr(22)));

    emit_pack_and_store_rgba8(&mut w);
    standard_bench_nyxs(&w, 0, 0, true)
}

/// Generate crisp 160x160 obsidian/emerald cover art PNG bytes for `nyxia-bench.szvd`.
#[must_use]
pub fn build_bench_cover_png() -> Vec<u8> {
    let w = 160usize;
    let h = 160usize;
    let mut rgba = vec![0u8; w * h * 4];
    for y in 0..h {
        for x in 0..w {
            let nx = (x as f32 + 0.5) / w as f32 * 2.0 - 1.0;
            let ny = (y as f32 + 0.5) / h as f32 * 2.0 - 1.0;
            let dist = (nx * nx + ny * ny).sqrt();
            let diamond = nx.abs() + ny.abs();

            // Obsidian base with subtle emerald radial glow
            let glow = (1.0 - (dist * 0.95).clamp(0.0, 1.0)).powf(2.0);
            let mut r = 10.0 + glow * 10.0;
            let mut g = 15.0 + glow * 90.0;
            let mut b = 14.0 + glow * 55.0;

            // Outer emerald border ring
            if (0.78..0.85).contains(&diamond) {
                r = 16.0;
                g = 185.0;
                b = 129.0;
            }
            // Inner geometric prism
            if diamond < 0.48 {
                let shade = 0.6 + 0.4 * (nx - ny);
                r = 22.0 * shade;
                g = 211.0 * shade;
                b = 153.0 * shade;
            }
            // Subtle scanline grid
            if y % 8 == 0 && x % 8 == 0 {
                g = (g + 18.0).min(255.0);
            }

            let idx = (y * w + x) * 4;
            rgba[idx] = r.clamp(0.0, 255.0) as u8;
            rgba[idx + 1] = g.clamp(0.0, 255.0) as u8;
            rgba[idx + 2] = b.clamp(0.0, 255.0) as u8;
            rgba[idx + 3] = 255;
        }
    }
    encode_rgba_png(w, h, &rgba).expect("encode bench cover PNG")
}

/// Page 10 (`dxil-sm66`): Clean-room DXIL SM 6.6 (`cs_6_6`) shader with
/// `ResourceDescriptorHeap[]` bindless indexing, structured `for` loop, and `if`/`else` branching.
#[must_use]
pub fn build_bench_dxil_sm66() -> Vec<u8> {
    include_bytes!("../../shaders/dxil_sm66_bench.dxil").to_vec()
}
